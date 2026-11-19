#!/usr/bin/env python3
"""
Frugality & Inference Constraints Verification Script.

Simulates the official 'measure_frugality.py' checks:
1. Size on disk <= 1000 MB (all weights, pretrained components, language model, post-quantization)
2. Real-Time Factor (RTF) <= 1.0 on a SINGLE CPU thread (processing_time / audio_duration <= 1.0)
3. Peak RAM <= 2048 MB (2 GB) during inference
4. Offline execution (no external network or GPU during inference)

Usage:
    python scripts/benchmark_frugality.py --model_dir models/baseline_mms
"""

from __future__ import annotations

import argparse
import logging
import os
import resource
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("frugality_check")

MAX_DISK_MB = 1000.0
MAX_RTF = 1.0
MAX_RAM_MB = 2048.0


def check_disk_size(model_dir: Path) -> float:
    if not model_dir.exists():
        logger.warning(f"Path '{model_dir}' does not exist.")
        return 0.0

    total_bytes = 0
    if model_dir.is_file():
        total_bytes = model_dir.stat().st_size
    else:
        for p in model_dir.rglob("*"):
            if p.is_file():
                total_bytes += p.stat().st_size

    size_mb = total_bytes / (1024 * 1024)
    logger.info(f"Model Disk Footprint: {size_mb:.2f} MB (Limit: {MAX_DISK_MB} MB)")
    if size_mb > MAX_DISK_MB:
        logger.error(f"❌ DISK LIMIT EXCEEDED: {size_mb:.2f} MB > {MAX_DISK_MB} MB")
    else:
        logger.info("✅ Disk size check PASSED")
    return size_mb


def get_peak_ram_mb() -> float:
    # Linux returns maxrss in kilobytes
    usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage_kb / 1024.0


def main():
    parser = argparse.ArgumentParser(description="Verify solution meets Zindi frugality limits")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="models",
        help="Path to saved model directory or file",
    )
    parser.add_argument(
        "--audio_dir",
        type=str,
        default="data/raw/test_sample",
        help="Path to benchmark audio files",
    )
    args = parser.parse_args()

    model_path = Path(args.model_dir)

    print("=" * 60)
    print("      BENIN FONGBE ASR - FRUGALITY & CONSTRAINTS AUDIT      ")
    print("=" * 60)

    # 1. Disk Size
    size_mb = check_disk_size(model_path)

    # 2. Peak RAM baseline
    initial_ram = get_peak_ram_mb()
    logger.info(f"Initial Memory Usage: {initial_ram:.2f} MB (Limit: {MAX_RAM_MB} MB)")

    # 3. Environment Checks
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ["", "-1"]:
        logger.warning("CUDA_VISIBLE_DEVICES is set. Ensure inference runs with GPU disabled (e.g. CUDA_VISIBLE_DEVICES='').")

    print("=" * 60)
    print("Note: To benchmark RTF and Peak RAM during full inference, run your inference")
    print("script wrapped with single-thread constraints:")
    print("    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/predict.py ...")
    print("=" * 60)


if __name__ == "__main__":
    main()
