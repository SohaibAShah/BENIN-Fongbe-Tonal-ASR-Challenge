#!/usr/bin/env python3
"""
Fongbe ASR Inference Script.
Compliant with measure_frugality.py and Zindi submission format.

Usage:
    python scripts/infer.py --csv data/raw/Test.csv --root . --output submissions/sub_baseline.csv
    python scripts/infer.py --csv data/splits/val_reliable.csv --root . --output val_eval.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import (
    SeamlessM4TFeatureExtractor,
    Wav2Vec2BertForCTC,
    Wav2Vec2BertProcessor,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

# Enforce strict single-thread execution for CPU frugality
torch.set_num_threads(1)
if hasattr(torch, "set_num_interop_threads"):
    torch.set_num_interop_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.syllabify import syllabify


def load_audio(path: str | Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if sr != 16000:
        raise ValueError(f"Expected 16kHz audio, got {sr} in {path}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


def main():
    parser = argparse.ArgumentParser(description="Fongbe ASR Inference")
    parser.add_argument("--csv", required=True, help="Input CSV (id, audio_path)")
    parser.add_argument("--root", default=".", help="Root directory for audio files")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--model_dir", default="models/w2v_bert_baseline", help="Directory with model and processor")
    parser.add_argument("--weights", default=None, help="Explicit path to weights or model directory")
    parser.add_argument("--batch_size", type=int, default=1, help="Inference batch size (1 recommended for low RAM)")
    parser.add_argument("--use_quantized", action="store_true", default=True, help="Use dynamic INT8 quantized weights if available")
    args = parser.parse_args()

    model_dir = Path(args.weights) if args.weights and Path(args.weights).is_dir() else Path(args.model_dir)
    root_dir = Path(args.root).resolve()
    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "" else "cpu"

    # 1. Load tokenizer and processor
    vocab_file = model_dir / "vocab.json"
    if not vocab_file.exists():
        vocab_file = model_dir / "model" / "vocab.json"
    with open(vocab_file, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_file),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        bos_token=None,
        eos_token=None,
    )

    # Detect model type directly from config.json
    config_file = model_dir / "config.json"
    if not config_file.exists():
        config_file = model_dir / "model" / "config.json"
    
    with open(config_file, "r", encoding="utf-8") as f:
        config_data = json.load(f)
    
    is_w2v_bert = config_data.get("model_type") == "wav2vec2-bert"
    processor_dir = model_dir / "model" if (model_dir / "model").is_dir() else model_dir

    if is_w2v_bert:
        feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(str(processor_dir))
        processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
        model = Wav2Vec2BertForCTC.from_pretrained(
            str(processor_dir),
            pad_token_id=tokenizer.pad_token_id,
            vocab_size=len(tokenizer),
        )
    else:
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(processor_dir))
        processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
        model = Wav2Vec2ForCTC.from_pretrained(
            str(processor_dir),
            pad_token_id=tokenizer.pad_token_id,
            vocab_size=len(tokenizer),
        )

    # Load dynamic INT8 weights if requested and available on CPU
    quant_file = model_dir / "model_quant_int8.pt"
    if args.use_quantized and device == "cpu" and quant_file.exists():
        model = torch.quantization.quantize_dynamic(model.eval(), {torch.nn.Linear}, dtype=torch.qint8)
        model.load_state_dict(torch.load(quant_file, map_location="cpu", weights_only=True))
    else:
        model = model.to(device)

    model.eval()

    # 2. Read input CSV
    df = pd.read_csv(args.csv)
    id_col = "ID" if "ID" in df.columns else "id"
    path_col = "audio_path" if "audio_path" in df.columns else "path"

    ids = df[id_col].tolist()
    rel_paths = df[path_col].tolist()

    transcriptions = []
    syllabified_transcriptions = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(ids), args.batch_size):
            batch_ids = ids[i : i + args.batch_size]
            batch_paths = [root_dir / p for p in rel_paths[i : i + args.batch_size]]

            audios = [load_audio(p) for p in batch_paths]
            if is_w2v_bert:
                inputs = processor(audios, sampling_rate=16000, return_tensors="pt")
                features = inputs.input_features.to(device)
                mask = inputs.attention_mask.to(device)
                logits = model(input_features=features, attention_mask=mask).logits
            else:
                inputs = processor(audios, sampling_rate=16000, padding=True, return_tensors="pt")
                values = inputs.input_values.to(device)
                mask = inputs.attention_mask.to(device)
                logits = model(input_values=values, attention_mask=mask).logits

            pred_ids = logits.argmax(-1).cpu()
            decoded = processor.batch_decode(pred_ids, skip_special_tokens=True)

            for text in decoded:
                transcriptions.append(text)
                syllabified_transcriptions.append(syllabify(text))

    elapsed = time.perf_counter() - t0

    # Write output CSV (compatible with both measure_frugality and Zindi submission format)
    out_df = pd.DataFrame({
        "id": ids,
        "ID": ids,
        "transcription": transcriptions,
        "Target": syllabified_transcriptions,
    })
    out_df.to_csv(out_path, index=False)
    print(f"Inference complete: {len(ids)} items in {elapsed:.2f}s ({len(ids)/max(elapsed, 1e-4):.2f} items/s). Output saved to {out_path}")


if __name__ == "__main__":
    main()
