"""
Gradio interface for the LIAR2 RoBERTa MTL fake-news pipeline.

Run:
    python app.py           # local  http://127.0.0.1:7860
    python app.py --share   # Gradio public link
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import gradio as gr

from pipeline import FakeNewsPipeline, PredictionResult


def etherscan_url(tx_hash: str) -> str:
    return f"https://b-network.alastria.izer.tech/tx/{tx_hash}"

# ─── Speaker lookup ───────────────────────────────────────────────────────────

def _build_speaker_lookup() -> dict[str, tuple[int, int]]:
    """Load all CSV splits and return {speaker_lower: (real_count, fake_count)}.

    For each speaker, picks the row with the highest total statement count
    (real_count + fake_count) — that row has the most complete history.
    """
    csvs = [
        "Processed Data Binary Labels/train.csv",
        "Processed Data Binary Labels/valid.csv",
        "Processed Data Binary Labels/test.csv",
    ]
    frames = [pd.read_csv(p) for p in csvs if Path(p).exists()]
    if not frames:
        return {}
    df = pd.concat(frames, ignore_index=True)
    df["_total"] = df["real_count"].fillna(0) + df["fake_count"].fillna(0)
    best = (
        df.sort_values("_total", ascending=False)
          .drop_duplicates(subset="speaker")
          .set_index("speaker")
    )
    return {
        str(spk).lower().strip(): (int(row["real_count"]), int(row["fake_count"]))
        for spk, row in best.iterrows()
    }

_SPEAKER_LOOKUP: dict[str, tuple[int, int]] = _build_speaker_lookup()


_FALLBACK_COUNTS = (15, 14)  # training-set medians — neutral baseline for unknown speakers


def _resolve_counts(speaker: str) -> tuple[int, int]:
    """Return (real_count, fake_count) for the speaker.

    Falls back to the training-set median counts so an unknown speaker is
    treated as neutral rather than as a suspicious anonymous account.
    """
    return _SPEAKER_LOOKUP.get(speaker.lower().strip(), _FALLBACK_COUNTS)

# ─── NL explanation ───────────────────────────────────────────────────────────

_STOP_WORDS = {
    # articles / determiners
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "all",
    "both", "each", "every", "no", "few", "more", "most", "other", "such",
    # pronouns
    "i", "me", "my", "myself", "we", "us", "our", "you", "your", "he", "him",
    "his", "she", "her", "it", "its", "they", "them", "their", "who", "whom",
    "which", "what",
    # prepositions / conjunctions
    "in", "on", "at", "by", "for", "with", "about", "of", "from", "to", "up",
    "down", "out", "off", "over", "under", "into", "through", "during",
    "before", "after", "above", "below", "between", "and", "but", "or", "nor",
    "so", "yet", "if", "as", "than", "then", "once", "when", "where",
    "while", "because", "since", "although", "though", "whether",
    # auxiliary / copular verbs
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "may", "might",
    "must", "can", "could", "need", "dare",
    # common filler words
    "not", "also", "just", "very", "too", "here", "there", "now", "only",
    "even", "back", "still", "already", "however", "said", "says", "like",
    "one", "two", "three", "first", "second", "new", "many",
}


def explain_nl(result: PredictionResult, statement: str = "") -> str:
    """Return a one-sentence natural-language summary of the prediction."""
    confidence_pct = f"{result.confidence:.1%}"
    label = result.prediction

    stmt_lower = statement.lower()

    _PUNCT = str.maketrans("", "", ".,;:!?\"'()[]")

    def _is_keyword(token: str) -> bool:
        clean = token.translate(_PUNCT).strip().lower()
        if not clean:
            return False
        if statement and clean not in stmt_lower:
            return False
        if clean in _STOP_WORDS:
            return False
        return True

    content = [a for a in result.token_attributions if _is_keyword(a["token"])]
    base = f"The model classified this statement as {label} with {confidence_pct} confidence."
    if not content:
        return base

    # Positive score → pushes toward the predicted label; negative → pushes
    # toward the other label. Keep these separate so words that actually
    # argue *against* the verdict aren't presented as supporting it.
    supporting = [a for a in content if a["score"] > 0][:3]
    opposing = [a for a in content if a["score"] < 0][:2]

    other_label = next((n for n in result.probabilities if n != label), label)

    def _fmt(attrs):
        tokens = [f'"{a["token"].translate(_PUNCT).strip()}"' for a in attrs]
        if len(tokens) == 1:
            return tokens[0]
        if len(tokens) == 2:
            return f"{tokens[0]} and {tokens[1]}"
        return f"{tokens[0]}, {tokens[1]}, and {tokens[2]}"

    sentence = base
    if supporting:
        sentence += f" The strongest indicators of {label} were {_fmt(supporting)}."
    if opposing:
        verb = "is" if len(opposing) == 1 else "are"
        lead = "However, " if supporting else "Despite this, "
        sentence += f" {lead}{_fmt(opposing)} {verb} more typically associated with {other_label} statements."

    return sentence


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _highlight_html(statement: str, token_attributions: list, prediction: str) -> str:
    if not token_attributions or not statement:
        return (
            '<div style="border:1px solid #d1d5db; border-radius:8px; padding:14px 16px;">'
            '<span style="color:#9ca3af; font-size:0.9em;">Token highlight will appear here after attribution runs.</span>'
            '</div>'
        )

    _PUNCT = str.maketrans("", "", ".,;:!?\"'()[]-")
    score_map: dict[str, float] = {}
    for a in token_attributions:
        key = a["token"].lower().strip().translate(_PUNCT)
        if key:
            score_map[key] = a["score"]

    max_score = max((abs(s) for s in score_map.values()), default=1.0) or 1.0

    parts = []
    for word in statement.split():
        key = word.lower().strip().translate(_PUNCT)
        score = score_map.get(key)
        if score is None:
            parts.append(f'<span style="margin:0 1px">{word}</span>')
            continue

        alpha = min(0.85, abs(score) / max_score * 0.75 + 0.15)
        # positive score → toward predicted class;
        # flip color meaning so red always = Fake evidence, blue = Real evidence
        toward_fake = (score > 0 and prediction == "Fake") or (score < 0 and prediction == "Real")
        if toward_fake:
            bg = f"rgba(192,57,43,{alpha:.2f})"
        else:
            bg = f"rgba(41,128,185,{alpha:.2f})"
        text_col = "white" if alpha > 0.45 else "#111827"
        parts.append(
            f'<span style="background:{bg};color:{text_col};border-radius:3px;'
            f'padding:1px 5px;margin:0 1px">{word}</span>'
        )

    legend = (
        '<span style="background:rgba(192,57,43,0.55);border-radius:3px;'
        'padding:1px 6px;color:white;font-size:0.8em">red → Fake</span>'
        '&nbsp;&nbsp;'
        '<span style="background:rgba(41,128,185,0.55);border-radius:3px;'
        'padding:1px 6px;color:white;font-size:0.8em">blue → Real</span>'
    )
    return (
        '<div style="border:1px solid #d1d5db;border-radius:8px;padding:14px 16px;">'
        f'<p style="margin:0 0 10px 0">{legend}</p>'
        f'<p style="margin:0;font-size:1em;line-height:2.2">{" ".join(parts)}</p>'
        '</div>'
    )


def _explanation_html(text: str) -> str:
    if not text:
        return (
            '<div style="border:1px solid #d1d5db; border-radius:8px; padding:14px 16px;">'
            '<span style="color:#9ca3af; font-size:0.9em;">Explanation will appear here.</span>'
            '</div>'
        )
    return (
        '<div style="background:#eef2ff; border:1px solid #4f46e5; border-radius:8px; padding:14px 16px;">'
        f'<p style="margin:0; font-size:0.95em; line-height:1.7; color:#111827;">{text}</p>'
        '</div>'
    )


def _tx_link_html(tx_url: str, tx_hash: str, note: str = "Logged on-chain") -> str:
    short = tx_hash[:10] + "…" + tx_hash[-6:]
    return (
        f'<div style="background:#f0fdf4; border:1px solid #16a34a; border-radius:8px; padding:10px 14px; margin-top:8px;">'
        f'<span style="font-size:0.9em; font-weight:600; color:#15803d;">⛓ {note}</span>'
        f'<br><span style="font-size:0.8em; color:#374151; font-family:monospace;">{short}</span>'
        f'&nbsp;&nbsp;<a href="{tx_url}" target="_blank" style="font-size:0.8em; color:#4f46e5; text-decoration:none;">View on explorer ↗</a>'
        f'</div>'
    )


def _tx_loading_html() -> str:
    return (
        '<div style="background:#fefce8; border:1px solid #ca8a04; border-radius:8px; padding:10px 14px; margin-top:8px;">'
        '<span style="font-size:0.9em; font-weight:600; color:#92400e;">⛓ Logging to blockchain…</span>'
        '</div>'
    )


def _verdict_html(prediction: str, confidence: float) -> str:
    color = "#c0392b" if prediction == "Fake" else "#27ae60"
    icon  = "✗" if prediction == "Fake" else "✓"
    return (
        f'<div style="text-align:center; padding:12px 0;">'
        f'<span style="font-size:2.2em; font-weight:700; color:{color};">'
        f'{icon} {prediction.upper()}'
        f'</span>'
        f'<span style="font-size:1.1em; color:{color}; margin-left:10px;">'
        f'{confidence:.1%}'
        f'</span>'
        f'</div>'
    )


# ─── Pipeline (loaded once, lazily) ───────────────────────────────────────────

_pipe: FakeNewsPipeline | None = None

def _get_pipe() -> FakeNewsPipeline:
    global _pipe
    if _pipe is None:
        _pipe = FakeNewsPipeline()
        _pipe._load_model()
    return _pipe


# ─── Prediction callback ──────────────────────────────────────────────────────

def run_prediction(
    statement: str,
    speaker: str,
    subject: str,
    context: str,
    run_shap: bool,
):
    statement = (statement or "").strip()
    speaker   = (speaker   or "").strip()
    subject   = (subject   or "").strip()
    context   = (context   or "").strip()

    _empty_highlight = _highlight_html("", [], "")
    _empty_tx = ""
    if not statement:
        empty = gr.update(value="<p style='color:#888;text-align:center'>Enter a statement above.</p>")
        yield empty, {}, _explanation_html(""), _empty_highlight, _empty_tx
        return

    real_count, fake_count = _resolve_counts(speaker)

    kwargs = dict(
        statement=statement,
        speaker=speaker or "Unknown",
        subject=subject or "Unknown",
        context=context or "Unknown",
        justification="Not available",
        real_count=real_count,
        fake_count=fake_count,
    )

    # ── Step 1: fast prediction (no SHAP) — show immediately ──────────────
    try:
        fast = _get_pipe().predict(**kwargs, run_shap=False)
    except Exception as exc:
        err_html = f'<p style="color:#c0392b;font-weight:bold;">Error: {exc}</p>'
        yield gr.update(value=err_html), {}, _explanation_html(""), _empty_highlight, _empty_tx
        return

    verdict = _verdict_html(fast.prediction, fast.confidence)
    probs   = fast.probabilities
    yield gr.update(value=verdict), probs, _explanation_html("Computing explanation…"), _empty_highlight, _empty_tx

    if not run_shap:
        yield gr.update(value=verdict), probs, _explanation_html(explain_nl(fast, statement)), _empty_highlight, _empty_tx
        return

    # ── Step 2: attribution — update explanation + highlight when ready ────
    try:
        full        = _get_pipe().predict(**kwargs, run_shap=True)
        explanation_text = explain_nl(full, statement)
        explanation = _explanation_html(explanation_text)
        highlight   = _highlight_html(statement, full.token_attributions, full.prediction)
    except Exception as exc:
        full = None
        explanation_text = ""
        explanation = _explanation_html(f"(SHAP error: {exc})")
        highlight   = _empty_highlight

    # ── Step 3: log prediction + XAI artifact on-chain ────────────────────
    if full is not None:
        yield gr.update(value=verdict), probs, explanation, highlight, _tx_loading_html()
        try:
            log_result = _get_pipe().log_to_chain(
                full,
                statement=statement,
                speaker=speaker or "Unknown",
                subject=subject or "Unknown",
                context=context or "Unknown",
                explanation=explanation_text,
            )
            note = "Already logged on-chain" if log_result.get("already_logged") else "Logged on-chain"
            tx_hash = log_result["tx_hash"]
            tx_html = _tx_link_html(etherscan_url(tx_hash), tx_hash, note)
            yield gr.update(value=verdict), probs, explanation, highlight, tx_html
        except Exception as exc:
            print(f"[blockchain] logging failed: {exc}")



# ─── UI layout ────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="LIAR2 Fake News Detector", theme=gr.themes.Soft()) as demo:

        gr.Markdown(
            "## LIAR2 Fake News Detector\n"
            "RoBERTa MTL · 90% test accuracy"
        )

        with gr.Tabs():
            with gr.Tab("Analyse"):
                with gr.Row(equal_height=False):

                    # ── Left: inputs ──────────────────────────────────────────────
                    with gr.Column(scale=2, min_width=340):
                        statement_in = gr.Textbox(
                            label="Statement *",
                            placeholder="Enter the claim to classify…",
                            lines=4,
                        )

                        with gr.Accordion("Metadata (optional)", open=True):
                            with gr.Row():
                                speaker_in = gr.Textbox(label="Speaker",
                                                        placeholder="e.g. Donald Trump")
                                subject_in = gr.Textbox(label="Subject",
                                                        placeholder="e.g. health;covid")
                            context_in = gr.Textbox(
                                label="Context",
                                placeholder="e.g. a Facebook post, a campaign rally",
                            )

                        with gr.Row():
                            shap_check  = gr.Checkbox(
                                label="Run DeepLIFT (token attribution)",
                                value=True,
                            )
                            analyse_btn = gr.Button("Analyse", variant="primary", scale=1)

                    # ── Right: outputs ────────────────────────────────────────────
                    with gr.Column(scale=3, min_width=400):
                        verdict_out = gr.HTML(
                            value="<p style='color:#888;text-align:center'>Enter a statement above.</p>",
                        )
                        prob_out = gr.Label(label="Class probabilities", num_top_classes=2)
                        highlight_out = gr.HTML(
                            value=_highlight_html("", [], ""),
                            label="Token highlight",
                        )
                        explanation_out = gr.HTML(
                            value=_explanation_html(""),
                            label="Explanation",
                        )
                        tx_link_out = gr.HTML(value="")

                inputs = [
                    statement_in, speaker_in, subject_in,
                    context_in, shap_check,
                ]
                outputs = [verdict_out, prob_out, explanation_out, highlight_out, tx_link_out]

                analyse_btn.click(fn=run_prediction, inputs=inputs, outputs=outputs)
                statement_in.submit(fn=run_prediction, inputs=inputs, outputs=outputs)

    return demo


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true",
                        help="Create a Gradio public share link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    build_ui().launch(share=args.share, server_port=args.port)
