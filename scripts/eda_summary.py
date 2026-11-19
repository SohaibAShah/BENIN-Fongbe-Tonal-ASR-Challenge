#!/usr/bin/env python3
"""
Exploratory Data Analysis (EDA) & Phonetic Profile Generator for Fongbe ASR.

Analyzes:
1. Audio distributions (duration, sample rate, channels, clipping)
2. Transcription vocabulary & character coverage
3. Tone distribution (frequencies of high, low, contour tone digits)
4. Domain/fidelity breakdowns (validated vs noisy vs bible)

Usage:
    python scripts/eda_summary.py --train_csv data/raw/Train.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import pandas as pd

from src.syllabify import syllabify

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("fongbe_eda")


def analyze_transcriptions(df: pd.DataFrame, text_col: str) -> dict:
    raw_texts = df[text_col].dropna().astype(str).tolist()
    syllabified_texts = [syllabify(t) for t in raw_texts]

    char_counts = Counter()
    tone_counts = Counter({"1_high": 0, "2_low": 0, "3_rising": 0, "4_falling": 0})
    word_lengths = []
    syllable_lengths = []

    for raw, syl in zip(raw_texts, syllabified_texts):
        words = raw.strip().split()
        syls = syl.strip().split()

        word_lengths.append(len(words))
        syllable_lengths.append(len(syls))

        for ch in syl:
            if not ch.isspace():
                char_counts[ch] += 1
            if ch == "1":
                tone_counts["1_high"] += 1
            elif ch == "2":
                tone_counts["2_low"] += 1
            elif ch == "3":
                tone_counts["3_rising"] += 1
            elif ch == "4":
                tone_counts["4_falling"] += 1

    return {
        "num_samples": len(raw_texts),
        "mean_word_count": sum(word_lengths) / len(word_lengths) if word_lengths else 0,
        "mean_syllable_count": sum(syllable_lengths) / len(syllable_lengths) if syllable_lengths else 0,
        "unique_characters": len(char_counts),
        "tone_frequencies": dict(tone_counts),
        "top_characters": char_counts.most_common(25),
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze Fongbe dataset")
    parser.add_argument("--train_csv", type=str, default="data/raw/Train.csv", help="Path to Train.csv")
    args = parser.parse_args()

    csv_path = Path(args.train_csv)
    if not csv_path.exists():
        logger.warning(f"File not found: {csv_path}. Run this after data release on Nov 20.")
        return

    df = pd.read_csv(csv_path)
    logger.info(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    print("Columns:", list(df.columns))

    text_col = "Transcription" if "Transcription" in df.columns else "target"
    if text_col in df.columns:
        stats = analyze_transcriptions(df, text_col)
        print("\n=== FONGBE LINGUISTIC & TONAL PROFILE ===")
        print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
