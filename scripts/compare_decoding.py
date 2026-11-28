#!/usr/bin/env python3
"""
Evaluate Greedy Decoding vs Beam Search + LM Decoding on validation split.
Measures both official score (TSER, cond-TER) and latency/RTF.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor
import pyctcdecode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.syllabify import syllabify
from score import measure


def load_audio(path: str | Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/splits/val_reliable.csv")
    parser.add_argument("--root", default=".")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--model_dir", default="models/mms_300m_baseline/best_model")
    parser.add_argument("--lm_path", default="models/lm/fongbe_3gram.arpa")
    parser.add_argument("--beam_width", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=1.5)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    vocab_file = model_dir / "vocab.json"
    with open(vocab_file, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    id2token = {v: k for k, v in vocab.items()}
    pad_id = vocab.get("[PAD]", len(vocab) - 1)
    unk_id = vocab.get("[UNK]", len(vocab) - 2)

    def ctc_greedy(indices):
        res = []
        prev = None
        for idx in indices:
            if idx != prev:
                if idx not in (pad_id, unk_id):
                    tok = id2token.get(idx, "")
                    res.append(" " if tok == "|" else tok)
                prev = idx
        return "".join(res).strip()

    # Build pyctcdecode decoder
    labels = [None] * len(vocab)
    for k, v in vocab.items():
        if k == "[PAD]":
            labels[v] = ""
        elif k == "|":
            labels[v] = " "
        else:
            labels[v] = k

    print("Building pyctcdecode beam search decoder...")
    decoder = pyctcdecode.build_ctcdecoder(
        labels,
        kenlm_model_path=args.lm_path,
        alpha=args.alpha,
        beta=args.beta,
    )

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Wav2Vec2CTCTokenizer(str(vocab_file), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(model_dir))
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    model = Wav2Vec2ForCTC.from_pretrained(str(model_dir))
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()

    # Load validation data
    df = pd.read_csv(args.csv).iloc[: args.limit]
    root_dir = Path(args.root).resolve()

    references = df["transcription"].tolist()
    paths = df["audio_path"].tolist()

    greedy_preds = []
    beam_preds = []

    print(f"Running evaluation on {len(df)} utterances on {device}...")
    t0_greedy = time.perf_counter()
    all_logits = []

    with torch.no_grad():
        for p in paths:
            audio = load_audio(root_dir / p)
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            input_vals = inputs.input_values.to(device)
            if device == "cuda":
                input_vals = input_vals.half()
            logits = model(input_values=input_vals).logits[0]
            logits_np = logits.cpu().float().numpy()
            all_logits.append(logits_np)

            # Greedy decode
            pred_idx = logits_np.argmax(-1)
            raw_text = ctc_greedy(pred_idx)
            greedy_preds.append(syllabify(raw_text))

    t_greedy = time.perf_counter() - t0_greedy

    # Beam search decode
    t0_beam = time.perf_counter()
    for logits_np in all_logits:
        beam_raw = decoder.decode(logits_np, beam_width=args.beam_width)
        beam_preds.append(syllabify(beam_raw))
    t_beam = time.perf_counter() - t0_beam

    # Score both
    greedy_pairs = list(zip(references, greedy_preds))
    beam_pairs = list(zip(references, beam_preds))

    greedy_metrics = measure(greedy_pairs)
    beam_metrics = measure(beam_pairs)

    print("\n" + "=" * 50)
    print("RESULTS:")
    print(f"Greedy: Score = {greedy_metrics['score']:.4f} | TSER = {greedy_metrics['TSER']:.4f} | cond-TER = {greedy_metrics['TER_conditional']:.4f} | Time = {t_greedy:.2f}s")
    print(f"Beam+LM: Score = {beam_metrics['score']:.4f} | TSER = {beam_metrics['TSER']:.4f} | cond-TER = {beam_metrics['TER_conditional']:.4f} | Time = {t_beam:.2f}s (LM rescoring)")
    print("=" * 50)


if __name__ == "__main__":
    main()
