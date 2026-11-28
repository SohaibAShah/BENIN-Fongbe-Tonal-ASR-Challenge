#!/usr/bin/env python3
"""Build an automatically filtered uncertain training list from models/data_filter/clip_scores.csv.

Thresholds come from the reliable held-out speakers (clean transcripts), so they measure "worse than
the model's own error on clean data" rather than an arbitrary cut:
  drop       seg_ser > SEG_CUT                      transcript doesn't match the audio
  tone_low   seg_ser ok, cond_ter > TONE_CUT        words match, tones disagree (kept, weight 0.5)
  keep       otherwise                               (weight 1.0)

    .venv/bin/python scripts/filter_uncertain.py [--seg_q 0.95] [--tone_q 0.95]
writes Train_uncertain_filtered.csv (rows of Train_uncertain.csv + tier, weight, v2 scores)
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg_q", type=float, default=0.95, help="quantile of reliable-val seg_ser used as drop cut")
    ap.add_argument("--tone_q", type=float, default=0.95, help="quantile of reliable-val cond_ter used as tone cut")
    ap.add_argument("--min_syl", type=int, default=4, help="clips shorter than this many syllables: judge on absolute errors")
    args = ap.parse_args()

    s = pd.read_csv(ROOT / "models/data_filter/clip_scores.csv").drop_duplicates("id")
    q = lambda col, p: s[s.set == "reliable_val"][col].quantile(p)
    print("Per-set medians / 90th percentiles:")
    print(s.groupby("set")[["seg_ser", "tser", "cond_ter"]].quantile([0.5, 0.9]).unstack().round(3).to_string())

    seg_cut, tone_cut = q("seg_ser", args.seg_q), q("cond_ter", args.tone_q)
    print(f"\nCuts from reliable-val: seg_ser > {seg_cut:.3f} -> drop; cond_ter > {tone_cut:.3f} -> tone_low")

    u = s[s.set.str.startswith("uncertain")].copy()
    short = u.ref_syl < args.min_syl
    u["tier"] = "keep"
    u.loc[u.cond_ter > tone_cut, "tier"] = "tone_low"
    u.loc[(u.seg_ser > seg_cut) & ~short, "tier"] = "drop"
    u.loc[short & (u.seg_ser * u.ref_syl >= 2), "tier"] = "drop"  # tiny clips: 2+ wrong syllables = mismatch
    u["weight"] = u.tier.map({"keep": 1.0, "tone_low": 0.5, "drop": 0.0})

    summ = u.groupby(["set", "tier"]).agg(clips=("id", "size"), hours=("duration", lambda d: d.sum() / 3600)).round(1)
    print("\nTiers:\n" + summ.to_string())
    kept = u[u.tier != "drop"]
    print(f"\nKept {len(kept)}/{len(u)} clips, {kept.duration.sum() / 3600:.1f}/{u.duration.sum() / 3600:.1f} h")

    full = pd.read_csv(ROOT / "Train_uncertain.csv")
    out = full.merge(u[["id", "tier", "weight", "seg_ser", "tser", "cond_ter"]], on="id", how="inner")
    out = out[out.tier != "drop"]
    out.to_csv(ROOT / "Train_uncertain_filtered.csv", index=False)
    print(f"wrote Train_uncertain_filtered.csv: {len(out)} rows")


if __name__ == "__main__":
    main()
