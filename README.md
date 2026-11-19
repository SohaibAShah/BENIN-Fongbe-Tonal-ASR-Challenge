# BENIN Fongbe Tonal ASR Challenge (Zindi)

Automatic Speech Recognition (ASR) system for **Fongbe**, a tonal African language spoken by ~2.3M people in Benin. Built with a focus on **Frugal AI** for edge / offline CPU deployment.

Competition Link: [Zindi BENIN Fongbe Tonal ASR Challenge](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe)

---

## 1. Challenge Overview & Constraints

* **Task:** Transcribe spoken Fongbe audio into correctly spelled, fully tone-marked, syllabified text.
* **Evaluation Metric:** **Weighted Word Error Rate (WER)** evaluated on **tone-marked syllables** (generated via `syllabify()`).
  $$\text{Score} = \frac{\sum \sqrt{N_{\text{words}}} \times \text{WER}}{\sum \sqrt{N_{\text{words}}}}$$
* **Dataset:** ~370 hours of Fongbe speech (linguist-validated audio, noisy/uncertain tone annotations, and Bible readings).
* **Launch Date:** November 20, 2026, 12:00 UTC
* **Deadline:** December 13, 2026, 22:00 UTC
* **Prize Pool:** $5,000 USD (MTDI Benin, ASIN, IIDiA, Gates Foundation)

### ⚠️ Strict Eliminatory Constraints ("Frugal" Rules)
1. **Model Disk Size:** $\le 1000\text{ MB}$ (total disk footprint for all weights, tokenizers, LMs, post-quantization).
2. **Speed (Real-Time Factor):** $\text{RTF} \le 1.0$ on a **single CPU thread** (inference time $\le$ audio duration).
3. **RAM Footprint:** $\le 2\text{ GB}$ peak memory during inference.
4. **Environment:** Completely offline (no GPU, no external API calls at inference). Verified using `measure_frugality.py`.

---

## 2. Repository Layout

```
Zindigi_BENIN/
├── configs/               # Hyperparameter & pipeline configurations
├── data/
│   ├── raw/               # Downloaded archives, Train.csv, Test.csv, audio zips
│   ├── processed/         # Resampled audio (16kHz), manifest files, splits
│   └── splits/            # 5-fold cross-validation manifests
├── models/                # Trained checkpoints & ONNX INT8 quantized weights
├── notebooks/             # Exploratory Data Analysis & experiments
├── scripts/
│   ├── download_data.py   # Automated Zindi dataset downloader
│   ├── benchmark_frugality.py # Audit RTF, RAM, and disk footprint against limits
│   └── submit.py          # Formats and validates submission CSV
├── src/
│   ├── metrics.py         # Weighted Syllable WER implementation
│   ├── syllabify.py       # Fongbe syllabification and tone encoder
│   ├── dataset.py         # PyTorch Audio Dataset & feature extractor
│   └── model.py           # Pretrained backbone wrappers (MMS, CTC, Conformer)
├── submissions/           # Validated submission CSV files
├── requirements.txt
└── README.md
```

---

## 3. Quick Start

### Setup Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Download Competition Data (Unlocks Nov 20, 12:00 UTC)
```bash
export ZINDI_AUTH_TOKEN="<your_token>"
python scripts/download_data.py
```

### Check Frugality Limits
```bash
python scripts/benchmark_frugality.py --model_dir models/
```
