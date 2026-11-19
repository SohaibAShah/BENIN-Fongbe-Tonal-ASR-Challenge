#!/usr/bin/env python3
"""
Cross-Validation & Provenance Harness for Fongbe Tonal ASR.

Tracks experiment runs, out-of-fold (OOF) transcriptions, Weighted Syllable WER,
and frugality benchmarks (disk size, peak RAM, single-thread RTF) with full Git provenance.

Usage:
    python scripts/cv_harness.py --name mms300m_base --folds 5
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.metrics import compute_weighted_syllable_wer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cv_harness")


def get_git_state() -> Tuple[str | None, bool | None]:
    """Retrieves current Git commit SHA and checks for uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        diff = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return commit, bool(diff)
    except Exception:
        return None, None


def split_folds(
    df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
    speaker_col: str | None = None,
) -> pd.DataFrame:
    """Assigns fold indices, grouping by speaker if available to prevent acoustic leakage."""
    df = df.copy()
    if speaker_col and speaker_col in df.columns:
        from sklearn.model_selection import GroupKFold
        gkf = GroupKFold(n_splits=n_folds)
        df["fold"] = -1
        for fold, (_, val_idx) in enumerate(gkf.split(df, groups=df[speaker_col])):
            df.loc[val_idx, "fold"] = fold
    else:
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        df["fold"] = -1
        for fold, (_, val_idx) in enumerate(kf.split(df)):
            df.loc[val_idx, "fold"] = fold

    return df


def main():
    parser = argparse.ArgumentParser(description="Run reproducible CV experiments")
    parser.add_argument("--name", type=str, required=True, help="Experiment identifier (e.g. mms300m_int8_v1)")
    parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument("--train_csv", type=str, default="data/raw/Train.csv", help="Path to Train.csv")
    parser.add_argument("--model", type=str, default="facebook/mms-300m", help="Backbone model")
    parser.add_argument("--notes", type=str, default="", help="Experiment description/hypothesis")
    args = parser.parse_args()

    commit_sha, is_dirty = get_git_state()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ROOT / "runs" / f"{args.name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info(f"BENIN FONGBE ASR — EXPERIMENTAL RUN: {args.name}")
    logger.info(f"Directory: {run_dir}")
    logger.info(f"Git Commit: {commit_sha} (dirty: {is_dirty})")
    logger.info("=" * 60)

    train_csv = Path(args.train_csv)
    if not train_csv.exists():
        logger.warning(
            f"Dataset '{train_csv}' not yet present. (Dataset unlocks Nov 20, 12:00 UTC)."
        )
        # Generate initial manifest stub for reproducibility tracking
        manifest = {
            "name": args.name,
            "timestamp": timestamp,
            "git_commit": commit_sha,
            "git_dirty": is_dirty,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "folds": args.folds,
            "model": args.model,
            "notes": args.notes,
            "status": "INITIALIZED",
        }
        with open(run_dir / "record.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        logger.info(f"Saved run initialization manifest to {run_dir / 'record.json'}")
        return

    df = pd.read_csv(train_csv)
    speaker_col = "Speaker" if "Speaker" in df.columns else None
    df_folds = split_folds(df, n_folds=args.folds, speaker_col=speaker_col)

    splits_path = ROOT / "data" / "splits" / f"folds_{args.folds}.csv"
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    df_folds.to_csv(splits_path, index=False)
    logger.info(f"Saved stratified folds to {splits_path}")


if __name__ == "__main__":
    main()
