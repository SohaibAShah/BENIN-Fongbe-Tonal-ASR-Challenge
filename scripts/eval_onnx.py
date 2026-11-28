#!/usr/bin/env python3
"""Accuracy cost of the INT8 ONNX model: same clips as the PyTorch log-prob cache of tune_decoder_tonal.py.

    .venv/bin/python scripts/eval_onnx.py --system models/w2v_bert_v4_onnx/system --n_rel 200 --n_unc 150
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import soundfile as sf  # noqa: E402
import tune_decoder_tonal as T  # noqa: E402
from src.fbank import features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="models/w2v_bert_v4_onnx2/system")
    ap.add_argument("--ref_cache", default="models/lm_tuning/logprobs_w2v_bert_v4_colab_400_300.npy")
    ap.add_argument("--lm", default="models/lm_tuning/fongbe_3gram_noheldout_v4.arpa")
    ap.add_argument("--n_rel", type=int, default=200)
    ap.add_argument("--n_unc", type=int, default=150)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    ref = np.load(ROOT / args.ref_cache, allow_pickle=True).item()
    sets = T.build_sets(400, 300)
    n = {"reliable": args.n_rel, "uncertain": args.n_unc}
    for k in sets:
        assert sets[k]["transcription"].tolist() == ref["refs"][k], "eval sample differs from the cache"
    front = np.load(ROOT / args.system / "features.npz")
    o = ort.SessionOptions()
    o.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(str(ROOT / args.system / "model_int8.onnx"), o, providers=["CPUExecutionProvider"])

    int8 = {}
    for k, df in sets.items():
        int8[k] = []
        for i, p in enumerate(df["audio_path"].tolist()[: n[k]], 1):
            a, _ = sf.read(str(ROOT / p), dtype="float32")
            if a.ndim > 1:
                a = a.mean(axis=1)
            x = features(a, front["mel_filters"], front["window"])
            lg = sess.run(["logits"], {"input_features": x})[0][0]
            lp = lg - lg.max(-1, keepdims=True)
            int8[k].append(lp - np.log(np.exp(lp).sum(-1, keepdims=True)))
            if i % 50 == 0:
                print(f"{k} {i}/{n[k]}", flush=True)
    out = ROOT / "models/lm_tuning" / f"logprobs_{Path(args.system).parent.name}_{args.n_rel}_{args.n_unc}.npy"
    refs = {k: ref["refs"][k][: n[k]] for k in sets}
    np.save(out, {"logprobs": int8, "refs": refs, "vocab": ref["vocab"]}, allow_pickle=True)

    labels = [None] * len(ref["vocab"])
    for t, i in ref["vocab"].items():
        labels[i] = "" if t == "[PAD]" else ("⁇" if t == "[UNK]" else (" " if t == "|" else t))
    models = {"pytorch fp16": {k: ref["logprobs"][k][: n[k]] for k in sets}, "onnx int8": int8}
    for name, lps in models.items():
        c = {"logprobs": lps, "refs": refs, "labels": labels}
        for dec, use_lm in (("greedy", False), ("LM a0.5 b1.0 beam64", True)):
            r = T.evaluate(c, 0.5, 1.0, 64, str(ROOT / args.lm), use_lm=use_lm)
            print(f"RESULT {name:13s} {dec:20s} rel={r['reliable']['sylWER']:.4f} unc={r['uncertain']['sylWER']:.4f} "
                  f"weighted={r['weighted_sylWER']:.4f}", flush=True)


if __name__ == "__main__":
    main()
