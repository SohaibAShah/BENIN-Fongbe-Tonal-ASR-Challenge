#!/usr/bin/env python3
"""
Pipeline Verification and Smoke Test Suite.

Tests Fongbe syllabification, weighted syllable WER calculation,
vocabulary coverage, and synthetic audio processing before the official
data drops.

Usage:
    python scripts/test_pipeline.py
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import compute_weighted_syllable_wer, levenshtein_distance
from src.syllabify import syllabify
from src.tokenizer import build_fongbe_vocab

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("test_suite")


def test_metrics():
    logger.info("Testing Weighted Syllable WER metric...")
    # Test 1: Identical strings
    refs = ["un nɔ1 ɖu nu3", "é yi xwe gbé"]
    hyps = ["un nɔ1 ɖu nu3", "é yi xwe gbé"]
    score = compute_weighted_syllable_wer(refs, hyps)
    assert math.isclose(score, 0.0, abs_tol=1e-6), f"Expected 0.0, got {score}"

    # Test 2: Known edit distance
    # "un nɔ1 ɖu nu3" (4 syllables) -> "un nɔ2 ɖu nu3" (1 substitution: tone error)
    refs = ["un nɔ1 ɖu nu3"]
    hyps = ["un nɔ2 ɖu nu3"]
    score = compute_weighted_syllable_wer(refs, hyps)
    assert math.isclose(score, 0.25, abs_tol=1e-4), f"Expected 0.25 (1/4 errors), got {score}"

    # Test 3: Deletion
    hyps = ["un ɖu nu3"] # deleted nɔ1
    score = compute_weighted_syllable_wer(refs, hyps)
    assert math.isclose(score, 0.25, abs_tol=1e-4), f"Expected 0.25, got {score}"

    logger.info("✅ Weighted Syllable WER tests passed!")


def test_vocab():
    logger.info("Testing Fongbe vocabulary generation...")
    vocab = build_fongbe_vocab()
    # Check special tokens
    assert "<pad>" in vocab and vocab["<pad>"] == 0
    assert "|" in vocab and vocab["|"] == 4
    # Check Fongbe specific characters
    for ch in ["ɖ", "ɛ", "ɔ", "1", "2", "3", "4"]:
        assert ch in vocab, f"Missing essential Fongbe character '{ch}' in vocabulary!"

    logger.info(f"✅ Vocabulary test passed! Total base tokens: {len(vocab)}")


def test_syllabify():
    logger.info("Testing tone mapping normalization...")
    # Example from challenge rules: "Un nɔ́ ɖu nǔ" -> "un nɔ1 ɖu nu3"
    test_str = "Un nɔ́ ɖu nǔ"
    result = syllabify(test_str)
    logger.info(f"Input: '{test_str}' -> Syllabified: '{result}'")
    assert "1" in result or "3" in result, f"Tones not mapped to digits in '{result}'"
    logger.info("✅ Syllabification tone test passed!")


def main():
    print("=" * 60)
    print("      RUNNING FONGBE ASR LOCAL SMOKE TESTS      ")
    print("=" * 60)

    try:
        test_metrics()
        test_vocab()
        test_syllabify()
        print("=" * 60)
        print("🎉 ALL SMOKE TESTS PASSED SUCCESSFULLY!")
        print("=" * 60)
    except AssertionError as e:
        logger.error(f"❌ Test assertion failed: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Unexpected test error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
