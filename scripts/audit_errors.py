#!/usr/bin/env python3
"""Error breakdown of cached v4 log-probs (see tune_decoder_tonal.py), plus a blank-penalty sweep.

    .venv/bin/python scripts/audit_errors.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import tune_decoder_tonal as T  # noqa: E402
from src.metrics import compute_weighted_syllable_wer  # noqa: E402
from src.syllabify import syllabify  # noqa: E402

LM = str(ROOT / "models/lm_tuning/fongbe_3gram_noheldout_v4.arpa")  # excludes the evaluated sentences


def breakdown(refs, hyps):
    c = Counter()
    for r, h in zip(refs, hyps):
        r, h = syllabify(r).split(), syllabify(h).split()
        c["ref"] += len(r)
        for op in Levenshtein.editops(r, h):
            if op.tag == "delete":
                c["deletion"] += 1
            elif op.tag == "insert":
                c["insertion"] += 1
            else:
                a, b = r[op.src_pos], h[op.dest_pos]
                if a.rstrip("12345") != b.rstrip("12345"):
                    c["sub: letters"] += 1
                elif not a[-1].isdigit():
                    c["sub: tone only, ref unmarked"] += 1
                elif not b[-1].isdigit():
                    c["sub: tone only, hyp unmarked"] += 1
                else:
                    c["sub: tone only, both marked"] += 1
    return c


def main():
    cache = np.load(ROOT / "models/lm_tuning/logprobs_w2v_bert_v4_colab_400_300.npy", allow_pickle=True).item()
    labels = [None] * len(cache["vocab"])
    for t, i in cache["vocab"].items():
        labels[i] = "" if t == "[PAD]" else ("⁇" if t == "[UNK]" else (" " if t == "|" else t))
    blank = cache["vocab"]["[PAD]"]
    for use_lm in (False, True):
        for pen in ((0.0,) if not use_lm else (-1.0, -0.5, 0.0, 0.5, 1.0, 2.0)):
            for name, lps in cache["logprobs"].items():
                refs = cache["refs"][name]
                adj = []
                for lp in lps:
                    x = lp.astype(np.float32).copy()
                    x[:, blank] -= pen
                    x -= np.log(np.exp(x).sum(-1, keepdims=True))
                    adj.append(x)
                if use_lm:
                    with T.Pool(4, initializer=T._init, initargs=(labels, LM, 0.5, 1.0)) as pool:
                        hyps = pool.map(T._decode, [(x, 64) for x in adj], chunksize=8)
                else:
                    hyps = [T.greedy(x, labels) for x in adj]
                c = breakdown(refs, hyps)
                n = c.pop("ref")
                err = sum(c.values())
                w = compute_weighted_syllable_wer([syllabify(r) for r in refs], [syllabify(h) for h in hyps])
                print(f"{'LM' if use_lm else 'greedy'} pen={pen:+.1f} {name:9s} sylWER={err / n:.4f} sqrtN-WER={w:.4f}", flush=True)
                if pen == 0:
                    print("   share of errors: " + ", ".join(f"{k} {v / err:.1%}" for k, v in c.most_common()), flush=True)


if __name__ == "__main__":
    main()
