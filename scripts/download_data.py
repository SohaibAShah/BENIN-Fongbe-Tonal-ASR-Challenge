#!/usr/bin/env python3
"""
Automated Zindi Dataset Downloader for BENIN Fongbe Tonal ASR Challenge.
Challenge slug: frugal-tonal-asr-challenge-for-fongbe

Usage:
    # Option 1: Using your Zindi Auth Token (recommended & fast)
    export ZINDI_AUTH_TOKEN="<your_token>"
    python scripts/download_data.py

    # Or pass token as flag:
    python scripts/download_data.py --token <your_token>

    # Option 2: Using zindi-cli credentials (if installed)
    python scripts/download_data.py --username <user> --password <pass>
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fongbe_download")

DEFAULT_COMPETITION = "frugal-tonal-asr-challenge-for-fongbe"
API_BASE = f"https://api.zindi.africa/v1/competitions/{DEFAULT_COMPETITION}/files/"


def download_with_token(token: str, dest_dir: Path, files: list[str] | None = None) -> bool:
    import requests

    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Connecting to Zindi API for '{DEFAULT_COMPETITION}' with auth token...")

    # Query file listing or use standard competition names
    target_files = files or [
        "Train_reliable.csv",
        "Train_uncertain.csv",
        "Train_religious.csv",
        "Test.csv",
        "SampleSubmission.csv",
        "audio_train_reliable_000.tar",
        "audio_test_000.tar",
        "audio_test_001.tar",
        "SHA256SUMS",
    ]

    downloaded = 0
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36",
        "auth_token": token,
    }

    for filename in target_files:
        target_path = dest_dir / filename
        if target_path.exists() and target_path.stat().st_size > 0:
            logger.info(f"File {filename} already exists ({target_path.stat().st_size / (1024*1024):.2f} MB), skipping.")
            downloaded += 1
            continue

        file_url = API_BASE + filename
        logger.info(f"Downloading {filename} from {file_url}...")
        try:
            with requests.get(file_url, headers=headers, stream=True, timeout=120) as resp:
                if resp.status_code == 200:
                    total_bytes = 0
                    with open(target_path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                                total_bytes += len(chunk)
                    logger.info(f"Saved {filename} ({total_bytes / (1024 * 1024):.2f} MB)")
                    downloaded += 1
                else:
                    logger.warning(
                        f"Skipped {filename} (HTTP {resp.status_code})."
                    )
        except Exception as e:
            logger.error(f"Error downloading {filename}: {e}")

    logger.info(f"Completed download attempt: {downloaded} files saved to {dest_dir}.")
    return downloaded > 0


def download_with_zindian(username: str, password: str, dest_dir: Path) -> bool:
    try:
        from zindi.user import Zindian
    except ImportError:
        logger.error(
            "Package 'zindi' not found. Install via 'pip install zindi' or provide --token."
        )
        return False

    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Logging into Zindi as '{username}'...")
    user = Zindian(username=username, fixed_password=password, to_print=True)
    user.select_a_challenge(challenge_id=DEFAULT_COMPETITION)

    logger.info(f"Downloading dataset files to {dest_dir}...")
    files = user.download_dataset(destination=str(dest_dir))
    logger.info(f"Downloaded {len(files)} files: {files}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Download BENIN Fongbe Tonal ASR Challenge datasets"
    )
    parser.add_argument(
        "--competition",
        type=str,
        default=DEFAULT_COMPETITION,
        help="Zindi competition ID slug",
    )
    parser.add_argument(
        "--dest",
        type=str,
        default="data/raw",
        help="Destination directory for raw data",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=os.getenv("ZINDI_AUTH_TOKEN"),
        help="Zindi auth token",
    )
    parser.add_argument(
        "--username",
        type=str,
        default=os.getenv("ZINDI_USERNAME"),
        help="Zindi username",
    )
    parser.add_argument(
        "--password",
        type=str,
        default=os.getenv("ZINDI_PASSWORD"),
        help="Zindi password",
    )
    args = parser.parse_args()

    dest = Path(args.dest)

    if args.token:
        download_with_token(args.token, dest)
    elif args.username and args.password:
        download_with_zindian(args.username, args.password, dest)
    else:
        logger.error(
            "No credentials supplied. Please provide --token <TOKEN> (or set ZINDI_AUTH_TOKEN) "
            "or --username and --password (or set ZINDI_USERNAME/ZINDI_PASSWORD)."
        )
        logger.info(
            f"You can also download files manually from https://zindi.world/competitions/{DEFAULT_COMPETITION}/data"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
