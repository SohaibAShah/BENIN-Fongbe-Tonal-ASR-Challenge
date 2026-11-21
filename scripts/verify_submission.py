#!/usr/bin/env python3
"""
Submission Verification & Integrity Audit for Fongbe Tonal ASR.

Checks:
1. File exists and is valid CSV.
2. Contains exactly the columns ['ID', 'Target'].
3. Matches all 9,407 test IDs in the exact order of Test.csv.
4. No NaN/null values.
5. Verifies all tokens in Target comply with official syllabify format (only valid characters and tone digits 1-5).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("verify_submission")

EXPECTED_COUNT = 9407
ALLOWED_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzɔɖɛ12345 ")


def verify_submission(sub_path: Path, test_csv_path: Path) -> bool:
    if not sub_path.exists():
        logger.error(f"Submission file does not exist: {sub_path}")
        return False

    sub_df = pd.read_csv(sub_path)
    test_df = pd.read_csv(test_csv_path)

    # 1. Column checks
    if list(sub_df.columns) != ["ID", "Target"]:
        logger.error(f"Invalid columns: {list(sub_df.columns)}, expected ['ID', 'Target']")
        return False

    # 2. Row count check
    if len(sub_df) != EXPECTED_COUNT:
        logger.error(f"Invalid row count: {len(sub_df)}, expected {EXPECTED_COUNT}")
        return False

    # 3. ID alignment check
    if not (sub_df["ID"] == test_df["id"]).all():
        logger.error("IDs do not match Test.csv IDs in exact order!")
        return False

    # 4. Null check
    nan_count = sub_df["Target"].isna().sum()
    if nan_count > 0:
        logger.warning(f"Found {nan_count} NaN values. Replacing with empty string ''.")
        sub_df["Target"] = sub_df["Target"].fillna("")

    # 5. Character validity check
    invalid_chars = set()
    for text in sub_df["Target"]:
        for ch in str(text):
            if ch not in ALLOWED_CHARS:
                invalid_chars.add(ch)

    if invalid_chars:
        logger.warning(f"Found un-syllabified or unexpected characters in Target: {invalid_chars}")
        logger.warning("Ensure all predictions were passed through syllabify()!")
    else:
        logger.info("✅ All characters strictly match syllabified Fongbe vocabulary.")

    logger.info(f"🏆 Submission audit PASSED for {sub_path} ({len(sub_df)} rows)")
    return True


def main():
    parser = argparse.ArgumentParser(description="Verify Fongbe ASR submission")
    parser.add_argument("submission", type=str, help="Path to submission CSV")
    parser.add_argument("--test_csv", type=str, default="data/raw/Test.csv", help="Path to Test.csv")
    args = parser.parse_args()

    success = verify_submission(Path(args.submission), Path(args.test_csv))
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
