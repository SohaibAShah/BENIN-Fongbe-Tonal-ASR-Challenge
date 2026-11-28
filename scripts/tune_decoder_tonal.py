#!/usr/bin/env python3
"""Tone-aware KenLM decoder tuning (replaces tune_decoder.py, which scored syllabified text with
score.py and so ignored every tone).

Metrics per setting:
  sylWER  = WER over syllabify() tokens (tone digits kept), the leaderboard metric
  score   = score.py's 0.7*TSER + 0.3*condTER, measured on plain tone-marked text

Step 1 caches log-probs (one GPU pass); step 2 grid-searches alpha/beta on the cache.

    .venv/bin/python scripts/tune_decoder_tonal.py --model_dir models/w2v_bert_v2_religious/best_model
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from normalize import tonal_target  # noqa: E402
from score import measure  # noqa: E402
from src.syllabify import syllabify  # noqa: E402

W = {"reliable": 0.35, "uncertain": 0.33}  # share of each domain in Test.csv (religious ~0.32 has no held-out set)


def syl_wer(refs, hyps):
    from rapidfuzz.distance import Levenshtein
    e = n = 0
    for r, h in zip(refs, hyps):
        rt, ht = syllabify(r).split(), syllabify(h).split()
        e += Levenshtein.distance(rt, ht)
        n += len(rt)
    return e / max(1, n)


def build_sets(n_rel, n_unc):
    def prep(csv):
        d = pd.read_csv(ROOT / csv)
        d["target"] = d["transcription"].map(tonal_target).str.strip()
        return d[d["audio_path"].map(lambda p: (ROOT / p).exists()) & (d["target"] != "")]
    rel = prep("Train_reliable.csv")
    unc = prep("Train_uncertain.csv")
    return {
        # held-out speakers, never trained on
        "reliable": rel[rel.recommended_validation == 1].sample(n_rel, random_state=7),
        # photo descriptions longer than 15 s were filtered out of training, so they are unseen
        "uncertain": unc[(unc.duration > 15) & (unc.duration <= 25)].sample(n_unc, random_state=7),
    }


def cache_logprobs(model_dir, sets, cache):
    import torch
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_w2v_bert import load_audio

    proc = Wav2Vec2BertProcessor.from_pretrained(model_dir)
    model = Wav2Vec2BertForCTC.from_pretrained(model_dir).to("cuda").half().eval()
    out = {}
    with torch.no_grad():
        for name, df in sets.items():
            lps = []
            for p in df["audio_path"]:
                f = proc.feature_extractor(load_audio(ROOT / p), sampling_rate=16000, return_tensors="pt")
                logits = model(input_features=f.input_features.to("cuda").half()).logits[0].float()
                lps.append(torch.log_softmax(logits, -1).cpu().numpy())
            out[name] = lps
            print(f"cached {name}: {len(lps)} utts", flush=True)
    np.save(cache, {"logprobs": out, "refs": {k: v["transcription"].tolist() for k, v in sets.items()},
                    "vocab": json.load(open(Path(model_dir) / "vocab.json"))}, allow_pickle=True)


_DEC = None


def _init(labels, lm, alpha, beta):
    global _DEC
    import pyctcdecode
    _DEC = pyctcdecode.build_ctcdecoder(labels, kenlm_model_path=lm, alpha=alpha, beta=beta)


def _decode(args):
    lp, beam = args
    return _DEC.decode(lp, beam_width=beam)


def greedy(lp, labels):
    ids = lp.argmax(-1)
    out, prev = [], None
    for i in ids:
        if i != prev and labels[i] not in ("", None, "⁇"):
            out.append(labels[i])
        prev = i
    return " ".join("".join(out).split())


def evaluate(cache, alpha, beta, beam, lm, procs=4, use_lm=True):
    labels = cache["labels"]
    res = {}
    for name, lps in cache["logprobs"].items():
        refs = cache["refs"][name]
        if use_lm:
            with Pool(procs, initializer=_init, initargs=(labels, lm, alpha, beta)) as pool:
                hyps = pool.map(_decode, [(lp, beam) for lp in lps], chunksize=8)
        else:
            hyps = [greedy(lp, labels) for lp in lps]
        res[name] = {"sylWER": syl_wer(refs, hyps), "score": measure(list(zip(refs, hyps)))["score"]}
    res["weighted_sylWER"] = sum(W[k] * res[k]["sylWER"] for k in W) / sum(W.values())
    res["weighted_score"] = sum(W[k] * res[k]["score"] for k in W) / sum(W.values())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/w2v_bert_v2_religious/best_model")
    ap.add_argument("--lm", default="models/lm/fongbe_3gram.arpa")
    ap.add_argument("--n_rel", type=int, default=400)
    ap.add_argument("--n_unc", type=int, default=300)
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--out_dir", default="models/lm_tuning")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"logprobs_{Path(args.model_dir).parent.name}_{args.n_rel}_{args.n_unc}.npy"
    if not cache_path.exists():
        cache_logprobs(str(ROOT / args.model_dir), build_sets(args.n_rel, args.n_unc), cache_path)
    cache = np.load(cache_path, allow_pickle=True).item()
    vocab = cache["vocab"]
    labels = [None] * len(vocab)
    for k, v in vocab.items():
        labels[v] = "" if k == "[PAD]" else ("⁇" if k == "[UNK]" else (" " if k == "|" else k))
    cache["labels"] = labels
    lm = str(ROOT / args.lm)

    rows = []

    def run(tag, a, b, beam=args.beam, use_lm=True):
        t = time.time()
        r = evaluate(cache, a, b, beam, lm, use_lm=use_lm)
        row = {"tag": tag, "alpha": a, "beta": b, "beam": beam,
               "rel_sylWER": r["reliable"]["sylWER"], "unc_sylWER": r["uncertain"]["sylWER"],
               "w_sylWER": r["weighted_sylWER"], "w_score": r["weighted_score"], "sec": time.time() - t}
        rows.append(row)
        print(f"{tag:10s} a={a:<4} b={b:<4} beam={beam:<3} rel={row['rel_sylWER']:.4f} unc={row['unc_sylWER']:.4f} "
              f"W-sylWER={row['w_sylWER']:.4f} W-score={row['w_score']:.4f} ({row['sec']:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out_dir / "grid_results.csv", index=False)

    run("greedy", 0, 0, use_lm=False)
    run("prev_sub4", 0.5, 1.0)   # used for the 3.3325 submission
    run("prev_sub5", 0.3, 0.5)   # "tuned" without tones
    for a, b in itertools.product([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0], [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0]):
        run("grid", a, b)
    best = min((r for r in rows if r["tag"] == "grid"), key=lambda r: r["w_sylWER"])
    for beam in (32, 64):
        run("best_beam", best["alpha"], best["beta"], beam=beam)
    print("BEST (weighted syllable WER):", json.dumps(min(rows, key=lambda r: r["w_sylWER"])), flush=True)


if __name__ == "__main__":
    main()
