#!/usr/bin/env python3
"""
Comprehensive Linguistic & Vocabulary Profiling of Fongbe Competition Corpora.
Extracts vocabulary, counts tone distributions, and analyzes text statistics
across Train_reliable, Train_uncertain, and Train_religious.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.normalize import tonal_target
from src.syllabify import syllabify
from src.tokenizer import build_fongbe_vocab, save_vocab

def analyze_dataset(name: str, csv_path: Path):
    df = pd.read_csv(csv_path)
    print("=" * 60)
    print(f"DATASET: {name} ({len(df):,d} rows)")
    print("=" * 60)

    # Clean text using official normalizer
    norm_texts = df["transcription"].dropna().map(tonal_target).tolist()
    syll_texts = [syllabify(t) for t in norm_texts]

    # Character counts
    char_counts = Counter()
    tone_counts = Counter({"1_high": 0, "2_low": 0, "3_rising": 0, "4_falling": 0, "5_mid": 0, "unmarked": 0})
    word_counts = []
    syllable_counts = []

    for raw, syl in zip(norm_texts, syll_texts):
        words = raw.strip().split()
        syls = syl.strip().split()
        word_counts.append(len(words))
        syllable_counts.append(len(syls))

        for ch in syl:
            if not ch.isspace():
                char_counts[ch] += 1

        for s in syls:
            last = s[-1]
            if last == "1":
                tone_counts["1_high"] += 1
            elif last == "2":
                tone_counts["2_low"] += 1
            elif last == "3":
                tone_counts["3_rising"] += 1
            elif last == "4":
                tone_counts["4_falling"] += 1
            elif last == "5":
                tone_counts["5_mid"] += 1
            else:
                tone_counts["unmarked"] += 1

    total_sylls = sum(syllable_counts)
    print(f"Total words:     {sum(word_counts):,d} (avg {sum(word_counts)/len(word_counts):.1f}/utt)")
    print(f"Total syllables: {total_sylls:,d} (avg {total_sylls/len(syllable_counts):.1f}/utt)")
    print(f"Unique characters: {len(char_counts)}")
    print("Tone Distribution (% of all syllables):")
    for k, v in sorted(tone_counts.items()):
        pct = (v / total_sylls * 100) if total_sylls > 0 else 0
        print(f"  {k:12s}: {v:8,d} ({pct:5.1f}%)")

    return char_counts, tone_counts

def main():
    reliable_path = ROOT / "data/raw/Train_reliable.csv"
    uncertain_path = ROOT / "data/raw/Train_uncertain.csv"
    religious_path = ROOT / "data/raw/Train_religious.csv"

    all_chars = Counter()
    for name, p in [("Train_reliable", reliable_path), ("Train_religious", religious_path), ("Train_uncertain", uncertain_path)]:
        if p.exists():
            c, _ = analyze_dataset(name, p)
            all_chars.update(c)

    print("\n" + "=" * 60)
    print("GLOBAL FONGBE VOCABULARY AUDIT")
    print("=" * 60)
    sorted_chars = sorted(all_chars.keys())
    print("All unique characters across all datasets:")
    print(" ".join(f"'{c}'" for c in sorted_chars))

    # Build and save official vocabulary
    vocab = build_fongbe_vocab(extra_chars=list(all_chars.keys()))
    vocab_path = ROOT / "configs/vocab/vocab.json"
    save_vocab(vocab, vocab_path)
    print(f"\n✅ Saved comprehensive Fongbe CTC vocabulary ({len(vocab)} tokens) to {vocab_path}")

if __name__ == "__main__":
    main()
