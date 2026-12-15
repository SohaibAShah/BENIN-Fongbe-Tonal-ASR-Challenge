# BENIN Fongbe Tonal ASR — Frugal Offline Speech Recognition

[![Competition](https://img.shields.io/badge/Zindi-BENIN%20Fongbe%20Tonal%20ASR-4F46E5?style=for-the-badge)](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe)
[![Backbone](https://img.shields.io/badge/Backbone-facebook%2Fw2v--bert--2.0-0EA5E9?style=for-the-badge)](https://huggingface.co/facebook/w2v-bert-2.0)
[![Deployment](https://img.shields.io/badge/Runtime-ONNX%20INT8%20CPU-10B981?style=for-the-badge)](#frugality-benchmark-results)
[![Frugality](https://img.shields.io/badge/Frugality-623.7MB%20%7C%20RTF%200.737%20%7C%201.00GB%20RAM-F59E0B?style=for-the-badge)](#frugality-benchmark-results)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](#quick-start)

A **frugal, 100% offline, single-core CPU** Automatic Speech Recognition (ASR) system for **Fongbe (*Fɔ̀ngbè*)**, a tonal Niger-Congo language spoken by ~2.3 million people in Benin. Built for the **[BENIN Fongbe Tonal ASR Challenge](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe)** ($5,000 USD prize pool organized by MTDI Benin, ASIN, IIDiA, and *J'aime Ma Langue* / Gates Foundation).

> **Competition Links:** [Challenge Overview](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe) · [Leaderboard](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe/leaderboard) · [Dataset & Rules](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe/data)

---

## Overview & Eliminatory Frugality Constraints

Fongbe is an isolating tonal language where pitch contours (High `´`, Low `` ` ``, Mid unmarked, Rising `ˇ`, Falling `ˆ`) directly distinguish lexical meaning and grammatical tense/aspect. Submissions are evaluated on **weighted Word Error Rate over tone-marked syllables** via the official `syllabify()` normalizer:

$$\text{Score} = \frac{\sum_{i} \sqrt{N_{\text{ref}, i}} \times \text{WER}_{\text{syllable}}(y_i, \hat{y}_i)}{\sum_{i} \sqrt{N_{\text{ref}, i}}}$$

Beyond accuracy, every prize-eligible solution must pass **four strict eliminatory constraints** verified by [`measure_frugality.py`](measure_frugality.py):

| Constraint | Requirement | Our Verified System | Status |
| :--- | :--- | :---: | :---: |
| **Disk Footprint** | $\le 1,000\text{ MB}$ (weights + vocab + LM) | **623.7 MB** | **PASS** |
| **Inference Speed** | $\text{RTF} \le 1.0$ on **1 CPU core** (`OMP_NUM_THREADS=1`) | **0.737** | **PASS** |
| **Peak Memory** | $\le 2.0\text{ GB}$ RAM | **1.003 GB** | **PASS** |
| **Execution Mode** | 100% offline (no GPU, no external APIs) | Pure ONNX + NumPy CPU | **PASS** |

---

## Frugality Benchmark Results

Measured with [`measure_frugality.py`](measure_frugality.py) on 60 test clips (single CPU thread on AMD Ryzen 7 7435HS, AVX2):

| Metric | Initial INT8 ONNX (`15 clips`) | Optimized INT8 ONNX (`60 clips`) | Competition Limit |
| :--- | :---: | :---: | :---: |
| **Total Size (incl. 3-gram ARPA LM)** | 891.6 MB | **623.7 MB** | $\le 1,000\text{ MB}$ |
| **Single-Core CPU RTF** | 1.51 (FAIL) | **0.737 (PASS)** | $\le 1.0$ |
| **Peak RAM** | 2.176 GB (FAIL) | **1.003 GB (PASS)** | $\le 2.0\text{ GB}$ |

**Quantization Fidelity:**
* **Zindi Public Score:** `0.095197` (PyTorch FP16 `v4`) $\rightarrow$ **`0.095808`** (INT8 ONNX `v4`, only `+0.64%` relative delta while cutting footprint from ~2.4 GB to **623.7 MB** and running completely PyTorch-free on a single CPU core).
* **Local Validation (200 reliable + 150 uncertain clips, weighted syllable WER):** `0.1953` (PyTorch) $\rightarrow$ **`0.1973`** (Optimized INT8 ONNX).

---

## End-to-End Architecture

```mermaid
flowchart LR
    A["16 kHz Mono Audio"] --> B["Pure-NumPy Mel Filterbank<br/>(src/fbank.py)"]
    B --> C["Patched w2v-BERT 2.0 Conformer-CTC<br/>(ONNX Dynamic INT8, Single-Thread)"]
    C --> D["3-Gram Kneser-Ney KenLM<br/>Beam Search (beam=64, α=0.5, β=1.0)"]
    D --> E["syllabify()<br/>Tone-Marked Fongbe Text"]
```

---

## Key Engineering Breakthroughs

### 1. Multi-Domain Corpus Coverage (219.4 Hours)
Analysis of the 9,407 test utterances (`Test.csv`) revealed three distinct acoustic and lexical domains. Training across all three drove the major accuracy breakthroughs:
* **Conversational Reliable (`Train_reliable.csv`):** 47,885 utterances (**100.6h**) of linguist-verified speech.
* **Religious Reader (`Train_religious.csv`):** 16,275 utterances (**39.9h**) of `BIBLE_L01` scripture readings.
* **Protocol `p1` Photo Descriptions (`Train_uncertain.csv`):** 28,185 filtered utterances (**78.9h**) of spontaneous narrative speech.

### 2. Three-Part ONNX INT8 Optimization ([`scripts/onnx_patches.py`](scripts/onnx_patches.py), [`scripts/export_onnx.py`](scripts/export_onnx.py), [`src/fbank.py`](src/fbank.py))
Standard dynamic INT8 quantization of `facebook/w2v-bert-2.0` initially failed both RTF (`1.51`) and RAM (`2.176 GB`) limits. Three targeted optimizations resolved all bottlenecks:
1. **Conv1d-to-Linear Rewrite:** Rewrote pointwise and adapter `Conv1d` layers as `nn.Linear` so **88.8M convolution parameters** quantize cleanly to `MatMulInteger` / INT8.
2. **Relative-Position Bias Reformulation:** Replaced expensive `Einsum` relative-position operations with an equivalent fast formulation (logits match original PyTorch within `3e-5`).
3. **Offline Graph Fusion & PyTorch-Free Frontend:** Pre-fused the ONNX graph offline (runtime `ORT_DISABLE_ALL`) and replaced `transformers` / `torch` feature extraction with a pure-NumPy 80-bin mel filterbank ([`src/fbank.py`](src/fbank.py), matching `SeamlessM4TFeatureExtractor` within `1e-5`).

### 3. Decoding Fixes, Error Audit & v5b Trainer
* **Decoder Calibration ([`scripts/infer.py`](scripts/infer.py)):** Fixed `log_softmax` input scaling and eliminated padded-frame decoding artifacts at `batch_size=1` with `beam_width=64`.
* **Error Audit & v5b Upgrades ([`scripts/audit_errors.py`](scripts/audit_errors.py), [`scripts/train_w2v_bert.py`](scripts/train_w2v_bert.py)):** Audited tone-only vs. letter/deletion errors and upgraded the trainer with active SpecAugment time/feature masking, dropout/layerdrop, InterCTC supervision (layers 8 & 16), and domain weighting.

---

## Iterative Leaderboard Progression

| Sub # | System & Configuration | Zindi Public Score | Notes |
| :---: | :--- | :---: | :--- |
| **1** | MMS-300M Baseline (100.6h, Greedy CTC) | `6.5779` *(initial scale)* | Initial baseline |
| **2** | MMS-300M + 3-Gram KenLM ($\alpha=0.5, \beta=1.5$) | `5.1818` *(initial scale)* | `-1.3961` gain from Kneser-Ney LM |
| **3** | w2v-BERT 2.0 v1 (100.6h) + 3-Gram KenLM | `4.4139` *(initial scale)* | Conformer backbone upgrade |
| **4** | w2v-BERT 2.0 v2 (+39.9h Religious) + KenLM | `3.3325` *(initial scale)* | `-1.0815` gain from religious domain |
| **5** | w2v-BERT 2.0 v2 + Tuned LM ($\alpha=0.3, \beta=0.5$) | `3.3233` *(initial scale)* | Reduced penalty on short tonal syllables |
| **6** | w2v-BERT 2.0 v2 + Beam 64 & `infer.py` Log-Softmax Fix | `3.1286` *(initial)* / `0.106782` *(new)* | `-0.1947` gain from clean frame decoding |
| **8** | w2v-BERT 2.0 v4 (219.4h Multi-Domain, 6k steps) + Beam 64 | **`0.095197`** *(new scale)* | `-10.9%` relative error reduction vs v2 |
| **9** | **Frugal INT8 ONNX v4** + Beam 64 (`models/w2v_bert_v4_onnx2/system`) | **`0.095808`** *(new scale)* | **Final verified frugal submission (623.7 MB, RTF 0.737)** |

*(Note: Zindi updated the public leaderboard display scale between Sub 6 and Sub 7; both scales are shown above for exact traceability.)*

---

## Repository Structure

```text
BENIN-Fongbe-Tonal-ASR-Challenge/
├── src/
│   ├── dataset.py               # PyTorch audio dataset & manifest loader
│   ├── fbank.py                 # Pure-NumPy 80-bin mel filterbank (PyTorch-free)
│   ├── metrics.py               # Weighted syllable WER evaluation
│   ├── model.py                 # Acoustic backbone wrappers
│   ├── normalize.py             # Official NFD Fongbe text normalizer
│   ├── score.py                 # Official TSER & conditional TER scorer
│   ├── syllabify.py             # Official Fongbe syllabification & tone encoder
│   └── tokenizer.py             # 41-token Fongbe CTC vocabulary & tokenizer
├── scripts/
│   ├── train_w2v_bert.py        # Multi-domain Conformer-CTC trainer (InterCTC, SpecAugment)
│   ├── export_onnx.py           # Patched ONNX export & dynamic INT8 quantization
│   ├── onnx_patches.py          # Conv1d->Linear & relative-position bias ONNX patches
│   ├── infer.py                 # PyTorch GPU/CPU CTC + KenLM beam-search inference
│   ├── infer_onnx.py            # Offline single-core ONNX INT8 + KenLM inference
│   ├── eval_onnx.py             # Quantized vs FP16 validation evaluator
│   ├── build_arpa.py            # Pure-Python Kneser-Ney n-gram ARPA LM builder
│   ├── tune_decoder.py          # Grid search for KenLM alpha/beta/beam parameters
│   ├── audit_errors.py          # Tonal vs lexical error breakdown diagnostics
│   ├── benchmark_frugality.py   # Local RTF / RAM / Disk profiler
│   └── verify_submission.py     # Submission format & tone-vocabulary integrity audit
├── colab/                       # Colab T4/L4 training & resume notebooks + CLI launcher
├── kaggle_v3/                   # Kaggle CPU/GPU training kernels & FLAC staging tools
├── configs/                     # Model hyperparameters & 41-token CTC vocab
├── measure_frugality.py         # Official competition frugality verifier
├── PLAN_PROGRESS.md             # Chronological experiment & benchmark log
├── HANDOFF.md                   # Detailed engineering handoff notes
└── requirements.txt             # Python dependencies
```

---

## Quick Start

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data Preparation & Language Model
Place the competition CSVs (`Train_reliable.csv`, `Train_religious.csv`, `Train_uncertain.csv`, `Test.csv`) and extracted `audio/` directories in the repository root, or download via [`scripts/download_data.py`](scripts/download_data.py) / [`scripts/download_gcs_data.py`](scripts/download_gcs_data.py).

Build the 3-gram Kneser-Ney ARPA language model:
```bash
python scripts/build_arpa.py --corpus data/processed/fongbe_corpus_normalized.txt --output models/lm/fongbe_3gram.arpa --order 3
```

### 3. Training (Multi-Domain w2v-BERT 2.0)
```bash
python scripts/train_w2v_bert.py \
  --train_csv Train_reliable.csv \
  --religious_csv Train_religious.csv \
  --uncertain_csv Train_uncertain.csv \
  --output_dir models/w2v_bert_v4 \
  --max_steps 6000 \
  --batch_size 2 \
  --grad_accum 8 \
  --lr 2.5e-5
```

### 4. Export & Quantize for Frugal CPU Deployment
```bash
python scripts/export_onnx.py \
  --model_dir models/w2v_bert_v4/best_model \
  --out models/w2v_bert_v4_onnx2
```

### 5. Offline Frugality Audit & Submission Verification
```bash
OMP_NUM_THREADS=1 python measure_frugality.py \
  --system_dir models/w2v_bert_v4_onnx2/system \
  --test_csv Test.csv

python scripts/verify_submission.py submissions/v4/sub_w2v_bert_v4_int8_lm_beam64.csv
```

---

## Acknowledgments

* **Organizers:** Benin Ministry of Digital Transformation & Innovation (MTDI), ASIN, IIDiA, *J'aime Ma Langue* (Gates Foundation), and **Zindi Africa**.
* **Pretrained Acoustic Backbone:** Meta AI [`facebook/w2v-bert-2.0`](https://huggingface.co/facebook/w2v-bert-2.0).
