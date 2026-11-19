#!/usr/bin/env python3
"""
ONNX Export and Dynamic INT8 Quantization Script.

Converts fine-tuned PyTorch Wav2Vec2/MMS models into optimized ONNX format,
applies dynamic INT8 quantization for ultra-fast single-thread CPU execution,
and verifies model size is strictly within the 1000 MB competition limit.

Usage:
    python scripts/export_onnx.py --model_dir models/mms300m_best --output_dir models/onnx_quant
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("export_onnx")


def export_to_onnx(
    model: Wav2Vec2ForCTC,
    output_onnx_path: Path,
    sample_rate: int = 16000,
) -> None:
    """Exports PyTorch Wav2Vec2 model to ONNX with dynamic sequence dimensions."""
    model.eval()
    logger.info("Tracing and exporting model to ONNX...")

    # Create dummy audio tensor: 1 utterance of 2 seconds
    dummy_input = torch.randn(1, 2 * sample_rate, dtype=torch.float32)

    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input_values"],
        output_names=["logits"],
        dynamic_axes={
            "input_values": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "time_frames"},
        },
    )

    size_mb = output_onnx_path.stat().st_size / (1024 * 1024)
    logger.info(f"✅ ONNX model successfully saved to {output_onnx_path} ({size_mb:.2f} MB)")


def quantize_onnx_model(
    input_onnx_path: Path,
    output_quant_path: Path,
) -> None:
    """Applies dynamic INT8 quantization to reduce disk footprint and accelerate CPU inference."""
    import onnxruntime
    from onnxruntime.quantization import QuantType, quantize_dynamic

    logger.info("Applying dynamic INT8 quantization...")
    quantize_dynamic(
        model_input=str(input_onnx_path),
        model_output=str(output_quant_path),
        weight_type=QuantType.QInt8,
    )

    quant_size_mb = output_quant_path.stat().st_size / (1024 * 1024)
    logger.info(f"✅ Quantized model saved to {output_quant_path} ({quant_size_mb:.2f} MB)")
    if quant_size_mb <= 1000.0:
        logger.info(f"🏆 Passes Frugality Disk Limit (<= 1000 MB): {quant_size_mb:.2f} MB")
    else:
        logger.error(f"❌ Exceeds 1000 MB limit: {quant_size_mb:.2f} MB")


def verify_onnx_inference(
    quant_onnx_path: Path,
    sample_rate: int = 16000,
) -> None:
    """Verifies that the quantized ONNX model runs on a single CPU thread with low latency."""
    import onnxruntime as ort

    logger.info("Verifying single-thread CPU execution...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(str(quant_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # Benchmark with 5 seconds of audio
    audio_dur = 5.0
    test_audio = np.random.randn(1, int(audio_dur * sample_rate)).astype(np.float32)

    # Warmup
    _ = session.run(None, {"input_values": test_audio})

    # Timed run
    start = time.perf_counter()
    outputs = session.run(None, {"input_values": test_audio})
    latency = time.perf_counter() - start

    rtf = latency / audio_dur
    logger.info(f"Single-Thread CPU Benchmark: {audio_dur:.1f}s audio processed in {latency*1000:.1f} ms")
    logger.info(f"Real-Time Factor (RTF): {rtf:.4f} (Limit: <= 1.0)")
    if rtf <= 1.0:
        logger.info("✅ RTF constraint PASSED!")
    else:
        logger.warning(f"⚠️ RTF exceeds limit: {rtf:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Export and quantize model for Frugal ASR")
    parser.add_argument("--model_dir", type=str, required=True, help="Path to trained PyTorch model")
    parser.add_argument("--output_dir", type=str, default="models/onnx_quant", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32_onnx = out_dir / "model_fp32.onnx"
    int8_onnx = out_dir / "model_int8.onnx"

    logger.info(f"Loading PyTorch model from {args.model_dir}...")
    model = Wav2Vec2ForCTC.from_pretrained(args.model_dir)

    # Step 1: Export FP32 ONNX
    export_to_onnx(model, fp32_onnx)

    # Step 2: Dynamic INT8 Quantization
    quantize_onnx_model(fp32_onnx, int8_onnx)

    # Step 3: Remove FP32 ONNX to conserve disk space if desired
    if fp32_onnx.exists():
        fp32_onnx.unlink()
        logger.info("Removed temporary FP32 ONNX export to minimize disk footprint.")

    # Step 4: Verify single-thread latency & RTF
    verify_onnx_inference(int8_onnx)


if __name__ == "__main__":
    main()
