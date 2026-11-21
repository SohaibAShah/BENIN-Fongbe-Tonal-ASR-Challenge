#!/usr/bin/env python3
"""
Prepares clean stratified train and validation splits based on official guidelines:
- Train_reliable with recommended_validation == 0: Main training set
- Train_reliable with recommended_validation == 1: Official unseen speaker validation set
- Normalizes all transcriptions with official normalize.tonal_target
"""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.normalize import tonal_target
from src.syllabify import syllabify

def main():
    data_dir = ROOT / "data/raw"
    splits_dir = ROOT / "data/splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and preparing official datasets...")
    # 1. Reliable dataset
    rel_path = data_dir / "Train_reliable.csv"
    if rel_path.exists():
        rel_df = pd.read_csv(rel_path)
        rel_df["target"] = rel_df["transcription"].map(tonal_target).str.strip()
        rel_df["syllabified_target"] = rel_df["transcription"].map(syllabify).str.strip()

        train_rel = rel_df[rel_df["recommended_validation"] == 0].copy()
        val_rel = rel_df[rel_df["recommended_validation"] == 1].copy()

        train_rel.to_csv(splits_dir / "train_reliable.csv", index=False)
        val_rel.to_csv(splits_dir / "val_reliable.csv", index=False)
        print(f"✅ Saved train_reliable: {len(train_rel):,d} rows ({train_rel['duration'].sum()/3600:.1f} h, {train_rel['speaker_id'].nunique()} speakers)")
        print(f"✅ Saved val_reliable:   {len(val_rel):,d} rows ({val_rel['duration'].sum()/3600:.1f} h, {val_rel['speaker_id'].nunique()} unseen speakers)")

    # 2. Religious dataset
    relig_path = data_dir / "Train_religious.csv"
    if relig_path.exists():
        relig_df = pd.read_csv(relig_path)
        relig_df["target"] = relig_df["transcription"].map(tonal_target).str.strip()
        relig_df["syllabified_target"] = relig_df["transcription"].map(syllabify).str.strip()
        relig_df.to_csv(splits_dir / "train_religious.csv", index=False)
        print(f"✅ Saved train_religious: {len(relig_df):,d} rows ({relig_df['duration'].sum()/3600:.1f} h, {relig_df['book'].nunique()} Bible books)")

    # 3. Uncertain dataset
    unc_path = data_dir / "Train_uncertain.csv"
    if unc_path.exists():
        unc_df = pd.read_csv(unc_path)
        unc_df["target"] = unc_df["transcription"].map(tonal_target).str.strip()
        unc_df["syllabified_target"] = unc_df["transcription"].map(syllabify).str.strip()
        unc_df.to_csv(splits_dir / "train_uncertain.csv", index=False)
        print(f"✅ Saved train_uncertain: {len(unc_df):,d} rows ({unc_df['duration'].sum()/3600:.1f} h, {unc_df['speaker_id'].nunique()} speakers)")

    print("\n🎉 Splits and pre-normalized targets ready in data/splits/!")

if __name__ == "__main__":
    main()
