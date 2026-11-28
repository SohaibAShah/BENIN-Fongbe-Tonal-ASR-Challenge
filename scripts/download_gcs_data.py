#!/usr/bin/env python3
"""
Automated Downloader for Fongbe Speech Data from Public Google Cloud Storage.
Bucket: https://storage.googleapis.com/fongbe/

Usage:
    # Download baseline archives (test + first reliable chunk, ~4.4 GB)
    python scripts/download_gcs_data.py --tier baseline

    # Download all reliable archives (all 106h reliable training + test, ~14 GB)
    python scripts/download_gcs_data.py --tier reliable

    # Download all available archives (~40 GB)
    python scripts/download_gcs_data.py --tier all
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GCS_BASE = "https://storage.googleapis.com/fongbe/"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("gcs_download")

ARCHIVES_BY_TIER = {
    "test": [
        "audio_test_000.tar",
        "audio_test_001.tar",
    ],
    "baseline": [
        "audio_test_000.tar",
        "audio_test_001.tar",
        "audio_train_reliable_000.tar",
    ],
    "reliable": [
        "audio_test_000.tar",
        "audio_test_001.tar",
        "audio_train_reliable_000.tar",
        "audio_train_reliable_001.tar",
        "audio_train_reliable_002.tar",
        "audio_train_reliable_003.tar",
        "audio_train_reliable_004.tar",
        "audio_train_reliable_005.tar",
    ],
    "religious": [
        "audio_train_religious_000.tar",
        "audio_train_religious_001.tar",
        "audio_train_religious_002.tar",
    ],
    "uncertain_p1": [
        "audio_train_uncertain_000.tar",
        "audio_train_uncertain_001.tar",
    ],
    "uncertain_p1_part2": [
        "audio_train_uncertain_002.tar",
        "audio_train_uncertain_003.tar",
    ],
    "uncertain_p1_part3": [
        "audio_train_uncertain_004.tar",
        "audio_train_uncertain_005.tar",
    ],
    "all": [
        "audio_test_000.tar",
        "audio_test_001.tar",
        "audio_train_reliable_000.tar",
        "audio_train_reliable_001.tar",
        "audio_train_reliable_002.tar",
        "audio_train_reliable_003.tar",
        "audio_train_reliable_004.tar",
        "audio_train_reliable_005.tar",
        "audio_train_religious_000.tar",
        "audio_train_religious_001.tar",
        "audio_train_religious_002.tar",
        "audio_train_uncertain_000.tar",
        "audio_train_uncertain_001.tar",
        "audio_train_uncertain_002.tar",
        "audio_train_uncertain_003.tar",
        "audio_train_uncertain_004.tar",
        "audio_train_uncertain_005.tar",
        "audio_train_uncertain_006.tar",
        "audio_train_uncertain_007.tar",
        "audio_train_uncertain_008.tar",
        "audio_train_uncertain_009.tar",
        "audio_train_uncertain_010.tar",
    ],
}


def download_file(url: str, dest_path: Path) -> bool:
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading {dest_path.name} from {url}...")
    start_time = time.time()

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req) as resp, open(temp_path, "wb") as out:
            total_size = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 4 * 1024 * 1024  # 4 MB chunks
            last_log = time.time()

            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_log > 10.0:
                    pct = (downloaded / total_size * 100) if total_size > 0 else 0
                    speed_mb = (downloaded / (now - start_time)) / (1024 * 1024)
                    logger.info(
                        f"  -> {dest_path.name}: {downloaded/(1024*1024):.1f}/{total_size/(1024*1024):.1f} MB "
                        f"({pct:.1f}%) @ {speed_mb:.1f} MB/s"
                    )
                    last_log = now

        temp_path.replace(dest_path)
        elapsed = time.time() - start_time
        logger.info(f"✅ Downloaded {dest_path.name} in {elapsed:.1f}s ({dest_path.stat().st_size / (1024*1024):.1f} MB)")
        return True
    except Exception as e:
        logger.error(f"❌ Failed downloading {dest_path.name}: {e}")
        if temp_path.exists():
            temp_path.unlink()
        return False


def extract_archive(tar_path: Path, extract_dir: Path, delete_after: bool = False) -> bool:
    done_marker = extract_dir / f".{tar_path.name}.done"
    if done_marker.exists():
        logger.info(f"Archive {tar_path.name} already extracted, skipping.")
        return True

    logger.info(f"Extracting {tar_path.name} to {extract_dir}...")
    start = time.time()
    try:
        with tarfile.open(tar_path) as tar:
            tar.extractall(extract_dir)
        done_marker.touch()
        elapsed = time.time() - start
        logger.info(f"✅ Extracted {tar_path.name} in {elapsed:.1f}s")
        if delete_after:
            tar_path.unlink()
            logger.info(f"Deleted archive {tar_path.name} to conserve disk space.")
        return True
    except Exception as e:
        logger.error(f"❌ Failed extracting {tar_path.name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download and extract Fongbe audio from public GCS")
    parser.add_argument(
        "--tier",
        type=str,
        default="baseline",
        choices=list(ARCHIVES_BY_TIER.keys()),
        help="Download tier: 'baseline' (test + 1 reliable ~4.4GB), 'reliable' (all reliable + test ~14GB), 'all' (~40GB)",
    )
    parser.add_argument(
        "--tar_dir",
        type=str,
        default="data/raw/tar_archives",
        help="Directory to store downloaded tar files",
    )
    parser.add_argument(
        "--extract_dir",
        type=str,
        default=".",
        help="Directory to extract into (defaults to project root so 'audio/' matches CSV audio_path)",
    )
    parser.add_argument(
        "--delete_tar",
        action="store_true",
        help="Delete tar archives after extraction",
    )
    args = parser.parse_args()

    tar_dir = ROOT / args.tar_dir
    extract_dir = ROOT / args.extract_dir
    tar_dir.mkdir(parents=True, exist_ok=True)

    targets = ARCHIVES_BY_TIER[args.tier]
    logger.info("=" * 60)
    logger.info(f"FONGBE PUBLIC GCS DOWNLOADER — TIER: {args.tier.upper()}")
    logger.info(f"Target archives: {len(targets)} files")
    logger.info(f"Download dir: {tar_dir}")
    logger.info(f"Extract dir:  {extract_dir}")
    logger.info("=" * 60)

    for archive_name in targets:
        tar_path = tar_dir / archive_name
        url = GCS_BASE + archive_name

        # Download if not already present
        if not tar_path.exists():
            success = download_file(url, tar_path)
            if not success:
                logger.error(f"Aborting sequence due to download failure on {archive_name}")
                sys.exit(1)

        # Extract
        extract_archive(tar_path, extract_dir, delete_after=args.delete_tar)

    logger.info("=" * 60)
    logger.info("🎉 All requested archives downloaded and extracted successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
