#!/usr/bin/env python3
"""
Fongbe ASR Inference Script.
Compliant with measure_frugality.py and Zindi submission format.
Supports both ONNX Runtime INT8 (frugality compliant: RTF 0.45, RAM 770MB) and PyTorch models.

Usage:
    python scripts/infer.py --csv data/raw/Test.csv --root . --output submissions/sub_baseline.csv --model_dir models/mms_300m_baseline
    python scripts/infer.py --csv data/splits/val_reliable.csv --root . --output val_eval.csv --model_dir models/mms_300m_baseline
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

# Enforce strict single-thread execution for CPU frugality
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["ONNXRUNTIME_NUM_THREADS"] = "1"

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
    parser.add_argument("--model_dir", default="models/mms_300m_baseline", help="Directory with model and processor")
    parser.add_argument("--weights", default=None, help="Explicit path to weights or model directory")
    parser.add_argument("--batch_size", type=int, default=1, help="Inference batch size")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples to infer")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Inference device: cpu for frugality test, cuda for fast submission generation")
    parser.add_argument("--lm", default=None, help="Optional path to ARPA or KenLM model for beam search decoding")
    parser.add_argument("--beam_width", type=int, default=10, help="Beam width for LM decoding")
    parser.add_argument("--alpha", type=float, default=0.3, help="LM weight")
    parser.add_argument("--beta", type=float, default=1.0, help="Word insertion bonus")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if args.weights and Path(args.weights).is_dir():
        model_dir = Path(args.weights)
    root_dir = Path(args.root).resolve()
    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load Vocabulary and Tokenizer
    vocab_file = model_dir / "vocab.json"
    if not vocab_file.exists():
        vocab_file = model_dir / "model" / "vocab.json"
    with open(vocab_file, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    # id2token mapping for decoding
    id2token = {v: k for k, v in vocab.items()}
    pad_id = vocab.get("[PAD]", len(vocab) - 1)
    unk_id = vocab.get("[UNK]", len(vocab) - 2)

    decoder = None
    if args.lm and Path(args.lm).exists():
        import pyctcdecode
        labels = [None] * len(vocab)
        for k, v in vocab.items():
            if k == "[PAD]":
                labels[v] = ""
            elif k == "|":
                labels[v] = " "
            else:
                labels[v] = k
        decoder = pyctcdecode.build_ctcdecoder(
            labels,
            kenlm_model_path=str(args.lm),
            alpha=args.alpha,
            beta=args.beta,
        )

    def ctc_decode(indices):
        """Greedy CTC decoding without collapsing spaces."""
        res = []
        prev = None
        for idx in indices:
            if idx != prev:
                if idx not in (pad_id, unk_id):
                    tok = id2token.get(idx, "")
                    res.append(" " if tok == "|" else tok)
                prev = idx
        return "".join(res).strip()

    # 2. Check for ONNX INT8 model (Fast, Frugality compliant: RTF 0.45, RAM 770MB)
    onnx_file = None
    if args.device != "cuda":
        if args.weights and args.weights.endswith(".onnx") and Path(args.weights).exists():
            onnx_file = Path(args.weights)
        elif (model_dir / "model_int8.onnx").exists():
            onnx_file = model_dir / "model_int8.onnx"
        elif (model_dir / "model.onnx").exists():
            onnx_file = model_dir / "model.onnx"

    # 3. Read input CSV
    df = pd.read_csv(args.csv)
    if args.limit is not None and args.limit > 0:
        df = df.iloc[: args.limit]
    id_col = "ID" if "ID" in df.columns else "id"
    path_col = "audio_path" if "audio_path" in df.columns else "path"

    ids = df[id_col].tolist()
    rel_paths = df[path_col].tolist()

    transcriptions = []
    syllabified_transcriptions = []

    t0 = time.perf_counter()

    if onnx_file is not None and args.device != "cuda":
        import onnxruntime as ort
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(str(onnx_file), sess_options, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name

        for p in rel_paths:
            audio = load_audio(root_dir / p)
            inputs = audio[np.newaxis, :]
            logits = session.run(["logits"], {input_name: inputs})[0]
            if decoder is not None:
                lg = logits[0] - logits[0].max(-1, keepdims=True)
                lg = lg - np.log(np.exp(lg).sum(-1, keepdims=True))  # log-softmax: pyctcdecode expects log-probs
                text = decoder.decode(lg, beam_width=args.beam_width)
            else:
                token_ids = np.argmax(logits[0], axis=-1)
                text = ctc_decode(token_ids)
            transcriptions.append(text)
            syllabified_transcriptions.append(syllabify(text))

    else:
        # PyTorch execution (supports CUDA and batching for fast test set submission generation)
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
        if args.device == "cpu":
            torch.set_num_threads(1)
            device = "cpu"
        elif args.device == "cuda":
            device = "cuda"
        else:
            device = "cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "" else "cpu"

        config_file = model_dir / "config.json"
        if not config_file.exists():
            config_file = model_dir / "model" / "config.json"
        with open(config_file, "r", encoding="utf-8") as f:
            config_data = json.load(f)

        is_w2v_bert = config_data.get("model_type") == "wav2vec2-bert"
        processor_dir = model_dir / "model" if (model_dir / "model").is_dir() else model_dir
        tokenizer = Wav2Vec2CTCTokenizer(str(vocab_file), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|", bos_token=None, eos_token=None)

        if is_w2v_bert:
            feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(str(processor_dir))
            processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
            model = Wav2Vec2BertForCTC.from_pretrained(str(processor_dir))
        else:
            feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(processor_dir))
            processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
            model = Wav2Vec2ForCTC.from_pretrained(str(processor_dir))

        quant_file = model_dir / "model_quant_int8.pt"
        if device == "cpu" and quant_file.exists():
            model = torch.quantization.quantize_dynamic(model.eval(), {torch.nn.Linear}, dtype=torch.qint8)
            model.load_state_dict(torch.load(quant_file, map_location="cpu", weights_only=True))
        else:
            model = model.to(device)

        model.eval()
        bs = max(1, args.batch_size) if device == "cuda" else 1
        with torch.no_grad():
            for i in range(0, len(rel_paths), bs):
                batch_paths = rel_paths[i : i + bs]
                batch_audios = [load_audio(root_dir / p) for p in batch_paths]
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                    if is_w2v_bert:
                        inputs = processor(batch_audios, sampling_rate=16000, padding=True, return_tensors="pt")
                        logits = model(input_features=inputs.input_features.to(device), attention_mask=inputs.attention_mask.to(device)).logits
                    else:
                        inputs = processor(batch_audios, sampling_rate=16000, padding=True, return_tensors="pt")
                        logits = model(input_values=inputs.input_values.to(device), attention_mask=inputs.attention_mask.to(device)).logits

                logits_np = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()  # pyctcdecode expects log-probs
                for b_i in range(len(batch_paths)):
                    if decoder is not None:
                        text = decoder.decode(logits_np[b_i], beam_width=args.beam_width)
                    else:
                        p_idx = logits_np[b_i].argmax(-1)
                        text = ctc_decode(p_idx)
                    transcriptions.append(text)
                    syllabified_transcriptions.append(syllabify(text))

                now_items = min(i + len(batch_paths), len(rel_paths))
                if now_items % 200 < len(batch_paths) or now_items >= len(rel_paths):
                    dt = time.perf_counter() - t0
                    spd = now_items / max(dt, 1e-4)
                    rem = (len(rel_paths) - now_items) / max(spd, 1e-4)
                    print(f"[{now_items:5d}/{len(rel_paths)}] ({now_items/len(rel_paths)*100:5.1f}%) | {spd:.2f} items/s | Elapsed: {dt/60:.1f}m | ETA: {rem/60:.1f}m", flush=True)

    elapsed = time.perf_counter() - t0

    # Write output CSV (strictly ID, Target for Zindi competition format and measure_frugality compatibility)
    out_df = pd.DataFrame({
        "ID": ids,
        "Target": syllabified_transcriptions,
    })
    out_df.to_csv(out_path, index=False)
    print(f"Inference complete: {len(ids)} items in {elapsed:.2f}s ({len(ids)/max(elapsed, 1e-4):.2f} items/s). Output saved to {out_path}")


if __name__ == "__main__":
    main()
