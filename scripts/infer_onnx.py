#!/usr/bin/env python3
"""Frugal CPU inference: INT8 ONNX w2v-BERT + KenLM beam search, one thread, offline, no PyTorch or transformers.

    python scripts/infer_onnx.py --csv {csv} --root {root} --output {output} \
        --system models/w2v_bert_v4_onnx2/system --lm models/lm/fongbe_3gram.arpa
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ONNXRUNTIME_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fbank import features  # noqa: E402
from src.syllabify import syllabify  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--output", required=True)
    ap.add_argument("--system", default=str(ROOT / "models/w2v_bert_v4_onnx2/system"))
    ap.add_argument("--lm", default=str(ROOT / "models/lm/fongbe_3gram.arpa"), help="'none' for greedy")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--beam_width", type=int, default=64)
    args = ap.parse_args()
    t0 = time.perf_counter()
    system = Path(args.system)

    vocab = json.loads((system / "vocab.json").read_text(encoding="utf-8"))
    labels = [None] * len(vocab)
    for k, v in vocab.items():
        labels[v] = "" if k == "[PAD]" else ("⁇" if k == "[UNK]" else (" " if k == "|" else k))

    decoder = None
    if args.lm != "none":
        import pyctcdecode
        decoder = pyctcdecode.build_ctcdecoder(labels, kenlm_model_path=args.lm, alpha=args.alpha, beta=args.beta)

    front = np.load(system / "features.npz")
    mel_filters, window = front["mel_filters"], front["window"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = False  # clips vary in length: do not keep the largest buffers resident
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # already fused at export
    session = ort.InferenceSession(str(system / "model_int8.onnx"), opts, providers=["CPUExecutionProvider"])

    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    id_col = "ID" if "ID" in rows[0] else "id"
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Target"])
        for n, r in enumerate(rows, 1):
            audio, sr = sf.read(str(Path(args.root) / r["audio_path"]), dtype="float32")
            if sr != 16000:
                raise ValueError(f"expected 16 kHz audio: {r['audio_path']}")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            feats = features(audio, mel_filters, window)
            logits = session.run(["logits"], {"input_features": feats})[0][0]
            if decoder is not None:
                lp = logits - logits.max(-1, keepdims=True)
                lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
                text = decoder.decode(lp, beam_width=args.beam_width)
            else:
                out, prev = [], None
                for i in logits.argmax(-1):
                    if i != prev and labels[i] not in ("", "⁇"):
                        out.append(labels[i])
                    prev = i
                text = " ".join("".join(out).split())
            w.writerow([r[id_col], syllabify(text)])
            if n % 50 == 0:
                print(f"{n}/{len(rows)} | {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"done: {len(rows)} clips in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
