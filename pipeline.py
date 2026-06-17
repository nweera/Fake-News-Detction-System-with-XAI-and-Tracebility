"""
End-to-end inference + DeepLIFT pipeline for the LIAR2 RoBERTa MTL model.

Usage
-----
    from pipeline import FakeNewsPipeline

    pipe = FakeNewsPipeline()
    result = pipe.predict(
        statement="Three doctors die suddenly after hospital mandates COVID vaccine.",
        subject="health",
        speaker="unknown",
    )
    print(result.prediction, result.confidence)
    for attr in result.token_attributions[:10]:
        print(f"  {attr['token']:20s}  {attr['score']:+.4f}")

Output fields
-------------
    prediction         : "Fake" or "Real"
    label              : 0 (Fake) or 1 (Real)
    confidence         : probability of the predicted class  [0, 1]
    probabilities      : {"Fake": float, "Real": float}
    token_attributions : list of {"token": str, "score": float},
                         sorted by |score| descending.
                         Positive score → pushes toward the predicted class.
                         Negative score → pushes away from the predicted class.
                         (Empty when run_attribution=False.)
    convergence_delta  : DeepLIFT completeness check (ideal: < 0.05).
                         Larger values indicate less reliable attributions.
                         Always 0.0 when n_baselines > 1 or run_attribution=False.
"""

from __future__ import annotations

import random
import string
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

LABEL_NAMES = ["Fake", "Real"]
_SPECIAL_TOKENS = {"<s>", "</s>", "<pad>", "<mask>", "<unk>"}
_DEFAULT_MODEL_PATH = "./best_RoBERTa_MTL"
_DEFAULT_BG_CSV = "Processed Data Binary Labels/test.csv"
_MAX_LENGTH = 256
_N_BACKGROUND = 120


# ─── Input serialisation ──────────────────────────────────────────────────────

def build_input_text(
    statement: str,
    subject: str,
    speaker: str,
    speaker_description: str,
    real_count,
    fake_count,
    context: str,
    justification: str,
) -> str:
    """Replicates the exact format used during fine-tuning."""
    return (
        f"Statement: {statement}"
        f" [SEP] Subject: {subject}"
        f" [SEP] Speaker: {speaker}"
        f" [SEP] Description: {speaker_description}"
        f" [SEP] Real count: {real_count}"
        f" [SEP] Fake count: {fake_count}"
        f" [SEP] Context: {context}"
        f" [SEP] Justification: {justification}"
    )


# ─── Model class ──────────────────────────────────────────────────────────────

def _make_mtl_class():
    """Builds and returns RobertaForVeracitySentimentMTL (deferred import)."""
    from transformers import RobertaPreTrainedModel, RobertaModel

    class RobertaForVeracitySentimentMTL(RobertaPreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.roberta = RobertaModel(config, add_pooling_layer=False)
            self.dropout = nn.Dropout(config.hidden_dropout_prob)
            self.veracity_classifier = nn.Linear(
                config.hidden_size, getattr(config, "num_labels", 2)
            )
            self.sentiment_classifier = nn.Linear(
                config.hidden_size, getattr(config, "num_sentiment_labels", 2)
            )
            self.post_init()

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            inputs_embeds=None,
            labels=None,
            sentiment_labels=None,
            **kwargs,
        ):
            outputs = self.roberta(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
            )
            cls_repr = self.dropout(outputs.last_hidden_state[:, 0])
            return {
                "logits": self.veracity_classifier(cls_repr),
                "sentiment_logits": self.sentiment_classifier(cls_repr),
            }

    return RobertaForVeracitySentimentMTL


class _EmbeddingModelWrapper(nn.Module):
    """Routes (inputs_embeds, attention_mask) through the encoder + veracity head.

    Captum DeepLIFT differentiates through inputs_embeds; attention_mask is
    passed as a non-differentiable constant via additional_forward_args.
    """

    def __init__(self, hf_model):
        super().__init__()
        self.hf_model = hf_model

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.hf_model.roberta(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask.long(),
        )
        cls_repr = self.hf_model.dropout(outputs.last_hidden_state[:, 0])
        return self.hf_model.veracity_classifier(cls_repr)


# ─── Result dataclass ─────────────────────────────────────────────────────────

@dataclass
class PredictionResult:
    prediction: str
    label: int
    confidence: float
    probabilities: dict
    token_attributions: list = field(default_factory=list)
    convergence_delta: float = 0.0

    def __repr__(self):
        top = self.token_attributions[:5]
        attr_str = ", ".join(f"{a['token']}({a['score']:+.3f})" for a in top)
        return (
            f"PredictionResult(prediction={self.prediction!r}, "
            f"confidence={self.confidence:.4f}, "
            f"delta={self.convergence_delta:.4f}, "
            f"top_tokens=[{attr_str}])"
        )


# ─── Token helpers ────────────────────────────────────────────────────────────

def _clean_token(tok: str) -> str:
    tok = tok.replace("Ġ", "").replace("▁", "")
    try:
        tok = tok.encode("latin-1").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        pass
    return tok.strip()


def _is_garbage(word: str) -> bool:
    if not word:
        return True
    if all(c in string.punctuation for c in word):
        return True
    if word.replace(".", "").replace(",", "").isdigit():
        return True
    if any(unicodedata.category(c) in ("Cc", "Cf", "Co", "Cs") for c in word):
        return True
    if any(c in word for c in ["Â", "Ġ", "ĸ", "Ĳ", "ĺ", "Ļ", "ģ", "â"]):
        return True
    return False


def _merge_subwords(tokens: list, scores: np.ndarray) -> list[dict]:
    """Merge BPE subword tokens into whole words by summing their scores."""
    words: list[dict] = []
    for tok, score in zip(tokens, scores):
        if tok in _SPECIAL_TOKENS:
            continue
        is_start = tok.startswith("Ġ") or tok.startswith("▁") or not words
        cleaned = _clean_token(tok)
        if not cleaned:
            continue
        if is_start:
            words.append({"token": cleaned, "score": float(score)})
        else:
            words[-1]["token"] += cleaned
            words[-1]["score"] += float(score)
    return words


# ─── Pipeline ─────────────────────────────────────────────────────────────────

class FakeNewsPipeline:
    """Single-statement inference pipeline with optional DeepLIFT attribution.

    Parameters
    ----------
    model_path:
        Path to the saved RoBERTa MTL checkpoint directory.
    background_csv:
        CSV with all metadata columns used to build the mean embedding baseline.
        Only required when run_attribution=True.
    n_background:
        Number of background samples used to compute the mean embedding baseline.
    n_baselines:
        1  → single mean baseline (fast, deterministic).
        >1 → average attributions over that many randomly drawn background
             embeddings (DeepLiftShap-style; more stable, n× slower).
    device:
        "cuda", "cpu", or None (auto-detect).
    seed:
        RNG seed for reproducible background sampling.
    """

    def __init__(
        self,
        model_path: str = _DEFAULT_MODEL_PATH,
        background_csv: Optional[str] = _DEFAULT_BG_CSV,
        n_background: int = _N_BACKGROUND,
        n_baselines: int = 1,
        device: Optional[str] = None,
        seed: int = 42,
    ):
        self._model_path = model_path
        self._background_csv = background_csv
        self._n_background = n_background
        self._n_baselines = n_baselines
        self._seed = seed
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self._tokenizer = None
        self._wrapped_model = None
        self._dl = None
        self._mean_baseline = None  # (1, L, H) — mean over background pool
        self._bg_embeds = None      # (N, L, H) — full pool for multi-baseline mode
        self._dl_ready = False
        self._model_hash = None     # lazily computed SHA-256 of the model weights

    # ── lazy loaders ──────────────────────────────────────────────────────────

    def _load_model(self):
        if self._model is not None:
            return
        from transformers import AutoTokenizer
        ModelClass = _make_mtl_class()
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)
        self._model = ModelClass.from_pretrained(self._model_path)
        self._model.eval()
        self._model.to(self._device)

    def _load_deeplift(self):
        if self._dl_ready:
            return
        from captum.attr import DeepLift
        import pandas as pd

        self._load_model()

        if self._background_csv is None:
            raise ValueError(
                "background_csv is required for DeepLIFT attribution. "
                "Pass a path to the test CSV, or set run_attribution=False."
            )

        df = pd.read_csv(self._background_csv)
        sample_rows = df.sample(
            n=min(self._n_background, len(df)), random_state=self._seed
        )

        # Build full-metadata background texts so the baseline matches
        # the same input format used during attribution.
        bg_texts = [
            build_input_text(
                statement=str(r.get("statement", "")),
                subject=str(r.get("subject", "")),
                speaker=str(r.get("speaker", "")),
                speaker_description=str(r.get("speaker_description", "")),
                real_count=r.get("real_count", 0),
                fake_count=r.get("fake_count", 0),
                context=str(r.get("context", "")),
                justification=str(r.get("justification", "")),
            )
            for _, r in sample_rows.iterrows()
        ]

        bg_inputs = self._tokenizer(
            bg_texts,
            padding="max_length",
            truncation=True,
            max_length=_MAX_LENGTH,
            return_tensors="pt",
        )

        dev = self._device
        emb_layer = self._model.get_input_embeddings()
        with torch.no_grad():
            self._bg_embeds = emb_layer(
                bg_inputs["input_ids"].to(dev).long()
            ).float()                                          # (N, L, H)

        self._mean_baseline = self._bg_embeds.mean(dim=0, keepdim=True)  # (1, L, H)

        self._wrapped_model = _EmbeddingModelWrapper(self._model).to(dev)
        self._dl = DeepLift(self._wrapped_model)
        self._dl_ready = True

    # ── inference ─────────────────────────────────────────────────────────────

    def _tokenize(self, text: str) -> dict:
        return self._tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=_MAX_LENGTH,
            return_tensors="pt",
        )

    def _infer(self, inputs: dict) -> tuple[int, np.ndarray]:
        dev = self._device
        with torch.no_grad():
            out = self._model(
                input_ids=inputs["input_ids"].to(dev),
                attention_mask=inputs["attention_mask"].to(dev),
            )
        probs = torch.softmax(out["logits"], dim=-1)[0].cpu().numpy()
        return int(probs.argmax()), probs

    # ── DeepLIFT attribution ──────────────────────────────────────────────────

    def _run_deeplift(self, inputs: dict, target: int) -> tuple[list[dict], float]:
        """Run DeepLIFT attribution toward the predicted class.

        Returns (token_attributions, convergence_delta).

        target should be the predicted class index (0=Fake, 1=Real):
            positive score → word pushes toward the predicted class
            negative score → word pushes away from the predicted class
        """
        dev = self._device
        emb_layer = self._model.get_input_embeddings()

        embeds    = emb_layer(inputs["input_ids"].to(dev).long()).float()  # (1, L, H)
        attn_mask = inputs["attention_mask"].to(dev)

        if self._n_baselines == 1:
            baseline = self._mean_baseline.detach().clone()
            attr, delta = self._dl.attribute(
                inputs=embeds,
                baselines=baseline,
                target=target,
                additional_forward_args=(attn_mask,),
                return_convergence_delta=True,
            )
            delta_val = float(delta.abs().item())
        else:
            idx = torch.randperm(self._bg_embeds.shape[0], device=dev)[: self._n_baselines]
            all_attrs = []
            for bi in idx:
                bl = self._bg_embeds[bi : bi + 1].detach()
                a = self._dl.attribute(
                    inputs=embeds,
                    baselines=bl,
                    target=target,
                    additional_forward_args=(attn_mask,),
                )
                all_attrs.append(a.detach())
            attr = torch.stack(all_attrs, dim=0).mean(dim=0)
            delta_val = 0.0  # not defined when averaging over multiple baselines

        token_scores = attr.sum(dim=-1).squeeze(0).detach().cpu().numpy()  # (L,)

        tokens = self._tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][0].cpu().numpy()
        )

        words = _merge_subwords(tokens, token_scores)
        words = [w for w in words if not _is_garbage(w["token"])]
        words.sort(key=lambda x: abs(x["score"]), reverse=True)
        return words, delta_val

    # ── public API ────────────────────────────────────────────────────────────

    def predict(
        self,
        statement: str,
        subject: str = "Unknown",
        speaker: str = "Unknown",
        speaker_description: str = "Unknown",
        real_count=0,
        fake_count=0,
        context: str = "Unknown",
        justification: str = "Not available",
        run_attribution: bool = True,
        run_shap: Optional[bool] = None,  # deprecated alias for run_attribution
    ) -> PredictionResult:
        """Run inference (and optionally DeepLIFT) on a single statement.

        Parameters
        ----------
        statement:           The claim to classify.
        subject:             Topic category.
        speaker:             Person who made the statement.
        speaker_description: Role/background of the speaker.
        real_count:          Speaker's historical true-statement count.
        fake_count:          Speaker's historical false-statement count.
        context:             Venue or occasion.
        justification:       Fact-checker's reasoning.
        run_attribution:     Whether to compute token attributions via DeepLIFT.
                             Set False for fast inference without explanation.
        """
        if run_shap is not None:
            run_attribution = run_shap
        self._load_model()
        if run_attribution:
            self._load_deeplift()

        text = build_input_text(
            statement, subject, speaker, speaker_description,
            real_count, fake_count, context, justification,
        )
        inputs   = self._tokenize(text)
        pred_idx, probs = self._infer(inputs)

        token_attributions: list[dict] = []
        delta = 0.0
        if run_attribution:
            token_attributions, delta = self._run_deeplift(inputs, target=pred_idx)

        return PredictionResult(
            prediction=LABEL_NAMES[pred_idx],
            label=pred_idx,
            confidence=float(probs[pred_idx]),
            probabilities={n: float(p) for n, p in zip(LABEL_NAMES, probs)},
            token_attributions=token_attributions,
            convergence_delta=delta,
        )

    # ── blockchain logging ────────────────────────────────────────────────────

    def log_to_chain(
        self,
        result: PredictionResult,
        statement: str,
        statement_id: Optional[str] = None,
        speaker: str = "Unknown",
        subject: str = "Unknown",
        context: str = "Unknown",
        explanation: str = "",
        top_n_features: int = 10,
    ) -> dict:
        """Log a prediction + XAI artifact on-chain (see blockchain/README.md).

        A small payload (statement hash, label, confidence, model hash,
        timestamp) is sent on-chain; the full artifact (statement text,
        metadata, top token attributions, explanation) is written to
        blockchain/artifacts/<statement_hash>.json.

        Requires blockchain/.env to be configured and `web3` / `python-dotenv`
        installed.

        Returns a dict with tx_hash, statement_hash, block_number, off_chain_path.
        """
        from chain_log import hash_file, log_artifact

        if self._model_hash is None:
            weights_path = Path(self._model_path) / "model.safetensors"
            self._model_hash = hash_file(weights_path) if weights_path.exists() else None

        top_features = [
            [a["token"], a["score"]] for a in result.token_attributions[:top_n_features]
        ]

        return log_artifact({
            "statement_id": statement_id,
            "statement_text": statement,
            "label": result.label,
            "confidence": result.confidence,
            "model_hash": self._model_hash,
            "speaker": speaker,
            "subject": subject,
            "context": context,
            "top_features": top_features,
            "explanation": explanation,
            "convergence_delta": result.convergence_delta,
        })


# ─── CLI smoke test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LIAR2 RoBERTa MTL inference pipeline")
    parser.add_argument("--statement", default=(
        "Three doctors from the same hospital 'die suddenly' in the same week, "
        "after the hospital mandated a fourth COVID-19 vaccine for employees."
    ))
    parser.add_argument("--subject",              default="health")
    parser.add_argument("--speaker",              default="Unknown")
    parser.add_argument("--speaker-description",  default="Unknown")
    parser.add_argument("--real-count",  type=int, default=0)
    parser.add_argument("--fake-count",  type=int, default=0)
    parser.add_argument("--context",              default="a Facebook post")
    parser.add_argument("--justification",        default="Not available")
    parser.add_argument("--no-attribution", action="store_true",
                        help="Skip DeepLIFT (faster, no token attributions)")
    parser.add_argument("--n-baselines", type=int, default=1,
                        help="Baselines to average: 1=fast, 20=DeepLiftShap-style")
    parser.add_argument("--model-path",      default=_DEFAULT_MODEL_PATH)
    parser.add_argument("--background-csv",  default=_DEFAULT_BG_CSV)
    parser.add_argument("--top-k", type=int, default=15,
                        help="Number of top tokens to display")
    args = parser.parse_args()

    print("Loading pipeline…")
    pipe = FakeNewsPipeline(
        model_path=args.model_path,
        background_csv=args.background_csv,
        n_baselines=args.n_baselines,
    )

    print("Running prediction…")
    result = pipe.predict(
        statement=args.statement,
        subject=args.subject,
        speaker=args.speaker,
        speaker_description=args.speaker_description,
        real_count=args.real_count,
        fake_count=args.fake_count,
        context=args.context,
        justification=args.justification,
        run_attribution=not args.no_attribution,
    )

    print()
    print(f"Prediction  : {result.prediction}")
    print(f"Confidence  : {result.confidence:.4f}")
    print(f"Fake prob   : {result.probabilities['Fake']:.4f}")
    print(f"Real prob   : {result.probabilities['Real']:.4f}")
    if result.convergence_delta:
        flag = "  ⚠ unreliable" if result.convergence_delta > 0.05 else ""
        print(f"Conv. delta : {result.convergence_delta:.4f}{flag}")

    if result.token_attributions:
        print(f"\nTop-{args.top_k} token attributions  (+ → Fake  |  − → Real):")
        for i, a in enumerate(result.token_attributions[: args.top_k], 1):
            bar = "█" * int(abs(a["score"]) * 20)
            sign = "+" if a["score"] >= 0 else "-"
            print(f"  {i:2d}. {a['token']:20s}  {sign}{abs(a['score']):.4f}  {bar}")
