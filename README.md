# Fake News Detection System &mdash; LIAR2

A web-based fake news detection system powered by a fine-tuned **RoBERTa Multi-Task Learning (MTL)** model, achieving **90.03% test accuracy** on the LIAR2 dataset. The system provides explainable predictions through **DeepLIFT token attribution** and logs every prediction to the **Alastria blockchain** for auditability and transparency.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Model Performance](#model-performance)
- [Requirements](#requirements)
- [Installation](#installation)
- [Folder Structure](#folder-structure)
- [How to Run](#how-to-run)
- [How to Use](#how-to-use)
- [Output](#output)
- [Blockchain Logging](#blockchain-logging)
- [CLI Usage](#cli-usage)
- [Notes](#notes)

---

## Features

- **Binary classification** of political statements as Fake or Real
- **Multi-Task Learning** &mdash; jointly trained on veracity and sentiment objectives for improved generalisation
- **Explainable AI (XAI)** &mdash; DeepLIFT token-level attribution highlights which words influenced the prediction, color-coded as red (Fake) or blue (Real)
- **Speaker credibility lookup** &mdash; automatically retrieves historical truth/falsehood counts for known speakers from the LIAR2 dataset
- **Blockchain audit trail** &mdash; every prediction (statement hash, label, confidence, top features, model hash, timestamp) is logged on-chain via a Solidity smart contract on the Alastria B-Network
- **Interactive web UI** built with Gradio

---

## Architecture

```
User Input (statement + metadata)
        |
        v
  Input Serialisation
  (statement [SEP] subject [SEP] speaker [SEP] ...)
        |
        v
  RoBERTa-base Encoder
        |
        +---> Veracity Head (Fake / Real)      [alpha = 0.7]
        |
        +---> Sentiment Head (auxiliary task)   [beta  = 0.3]
        |
        v
  DeepLIFT Attribution (optional)
  (Captum library, mean-embedding baseline from 120 background samples)
        |
        v
  Blockchain Logging
  (Alastria B-Network via Web3 + Solidity smart contract)
        |
        v
  Gradio Web Interface
```

---

## Model Performance

| Metric     | Score   |
|------------|---------|
| Accuracy   | 90.03%  |
| Precision  | 90.23%  |
| Recall     | 90.03%  |
| F1 Score   | 90.02%  |
| Sentiment Accuracy (auxiliary) | 92.39% |

**Confusion Matrix** (test set, n = 1,946):

|              | Predicted Fake | Predicted Real |
|--------------|:--------------:|:--------------:|
| **Actual Fake** | 842            | 131            |
| **Actual Real** | 63             | 910            |

- Base model: `roberta-base`
- Training: 5 epochs, MTL loss weighting &alpha; = 0.7 (veracity), &beta; = 0.3 (sentiment)
- Dataset: LIAR2 with binary labels (Fake / Real)

---

## Requirements

- **Python 3.10+**
- A **CUDA-capable GPU** is recommended but not required (CPU works, just slower)

---

## Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/<your-username>/Fake-News-Detection-System-XAI.git
   cd Fake-News-Detection-System-XAI
   ```

2. **Download the model weights** from Hugging Face:

   Download `model.safetensors` from [nweera/liar2-roberta-mtl-fake-news](https://huggingface.co/nweera/liar2-roberta-mtl-fake-news) and place it in the `best_RoBERTa_MTL/` folder:

   ```bash
   # Option A: using the Hugging Face CLI
   pip install huggingface_hub
   huggingface-cli download nweera/liar2-roberta-mtl-fake-news model.safetensors --local-dir best_RoBERTa_MTL

   # Option B: manual download
   # Download from https://huggingface.co/nweera/liar2-roberta-mtl-fake-news/tree/main
   # and place model.safetensors into best_RoBERTa_MTL/
   ```

3. **Create a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux / macOS
   venv\Scripts\activate           # Windows
   ```

4. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

5. **Configure blockchain logging** (optional):

   Create a `.env` file at `Blockchain/alastria-deployContract/.env` with the following variables:

   ```env
   RPC_URL=<Alastria B-Network RPC endpoint>
   PRIVATE_KEY=<your private key>
   CONTRACT_ADDRESS=<deployed contract address>
   CHAIN_ID=<chain ID>
   ```

   If you don't configure this, the app will still work for predictions and explanations &mdash; only the on-chain logging step will fail silently.

---

## Folder Structure

```
├── app.py                          # Gradio web interface
├── pipeline.py                     # Inference + DeepLIFT attribution pipeline
├── chain_log.py                    # Blockchain logging module
├── requirements.txt                # Python dependencies
│
├── best_RoBERTa_MTL/               # Trained model checkpoint
│   ├── config.json
│   ├── model.safetensors           # ⬇ Download from Hugging Face (not in repo)
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   ├── training_args.bin
│   ├── test_metrics.json
│   └── confusion_matrix.png
│
├── Processed Data Binary Labels/   # LIAR2 dataset (binary labels)
│   ├── train.csv
│   ├── valid.csv
│   └── test.csv
│
└── Blockchain/
    └── alastria-deployContract/
        └── .env                    # Blockchain credentials (not committed)
```

---

## How to Run

From inside the project folder:

```bash
python app.py
```

Then open your browser at **http://127.0.0.1:7860**

### Optional flags

| Flag       | Description                              |
|------------|------------------------------------------|
| `--share`  | Generate a public Gradio share link      |
| `--port N` | Use a custom port (default: 7860)        |

```bash
python app.py --share --port 8080
```

---

## How to Use

1. **Statement** *(required)* &mdash; paste the claim you want to classify.

2. **Metadata** *(optional, but improves accuracy)*:
   - **Speaker** &mdash; the person who made the statement (e.g. `donald trump`). If found in the dataset, their credibility history (real/fake statement counts) is used automatically.
   - **Subject** &mdash; topic tags (e.g. `health;economy`).
   - **Context** &mdash; where the statement was made (e.g. `a Facebook post`, `a campaign rally`).

3. **Run DeepLIFT** *(checkbox)* &mdash; enable token-level attribution to see which words pushed the prediction toward Fake (red) or Real (blue). Adds a few seconds of processing time.

4. Click **Analyse**.

---

## Output

| Element              | Description                                                                 |
|----------------------|-----------------------------------------------------------------------------|
| **Verdict**          | FAKE or REAL with confidence percentage                                     |
| **Class probabilities** | Probability score for each class                                         |
| **Token highlight**  | The statement with words color-coded by their influence (red = Fake, blue = Real) |
| **Explanation**      | One-sentence natural-language summary of the most influential words         |
| **Blockchain TX**    | Link to the on-chain transaction on the Alastria block explorer             |

---

## Blockchain Logging

Every prediction with DeepLIFT attribution enabled is automatically logged to the **Alastria B-Network** via the `FakeNewsXAIAuditLog.sol` smart contract. The on-chain payload includes:

- SHA-256 hash of the statement
- Predicted label and confidence
- Top 3 most influential tokens
- Truncated model hash (first 16 chars of SHA-256 of `model.safetensors`)
- UTC timestamp

This creates an immutable, tamper-proof audit trail of every prediction made by the system.

---

## CLI Usage

You can also run the pipeline directly from the command line without the web UI:

```bash
python pipeline.py \
  --statement "The unemployment rate has dropped to 3.5 percent." \
  --speaker "joe biden" \
  --subject "economy" \
  --context "a press conference"
```

### CLI flags

| Flag                  | Default                              | Description                        |
|-----------------------|--------------------------------------|------------------------------------|
| `--statement`         | (example claim)                      | The claim to classify              |
| `--speaker`           | `Unknown`                            | Speaker name                       |
| `--subject`           | `health`                             | Topic category                     |
| `--context`           | `a Facebook post`                    | Venue or occasion                  |
| `--no-attribution`    | *(off)*                              | Skip DeepLIFT for faster inference |
| `--n-baselines`       | `1`                                  | 1 = fast, 20 = DeepLiftShap-style  |
| `--top-k`             | `15`                                 | Number of top tokens to display    |
| `--model-path`        | `./best_RoBERTa_MTL`                          | Path to model checkpoint |
| `--background-csv`    | `Processed Data Binary Labels/test.csv`        | Background samples for DeepLIFT |

---

## Notes

- The model was trained on the **LIAR2** political fact-checking dataset with binary labels (Fake / Real).
- Speaker credibility (historical true/false statement counts) is looked up automatically from the training data when a speaker name is provided.
- Unknown speakers receive neutral fallback counts (training-set medians), so the model relies primarily on statement content.
- DeepLIFT uses a mean-embedding baseline computed from 120 randomly sampled test-set examples.
- The `n_baselines` parameter controls attribution stability: `1` is fast and deterministic; higher values average over multiple baselines (DeepLiftShap-style) for more stable but slower results.
