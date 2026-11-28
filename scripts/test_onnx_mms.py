#!/usr/bin/env python3
"""
Test ONNX Runtime INT8 for mms-300m: measures RTF and peak RAM on 1 thread.
"""
import os
import resource
import time
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import soundfile as sf
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["ONNXRUNTIME_NUM_THREADS"] = "1"
torch.set_num_threads(1)

print("1. Loading base model...")
base_name = "facebook/mms-300m"
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(base_name)
model = Wav2Vec2ForCTC.from_pretrained(base_name, vocab_size=37, ignore_mismatched_sizes=True).eval()

onnx_fp32 = "/tmp/mms_fp32.onnx"
onnx_int8 = "/tmp/mms_int8.onnx"

print("2. Exporting to ONNX...")
dummy_input = torch.randn(1, 16000 * 5)  # 5 seconds
torch.onnx.export(
    model,
    dummy_input,
    onnx_fp32,
    input_names=["input_values"],
    output_names=["logits"],
    dynamic_axes={"input_values": {1: "time"}, "logits": {1: "time"}},
    opset_version=18,
    dynamo=False,
    do_constant_folding=True,
)
del model
import gc
gc.collect()

print("3. Quantizing ONNX to INT8 (MatMul/Gemm)...")
quantize_dynamic(
    onnx_fp32,
    onnx_int8,
    weight_type=QuantType.QInt8,
    op_types_to_quantize=["MatMul", "Gemm"],
)
size_mb = os.path.getsize(onnx_int8) / (1024 * 1024)
print(f"ONNX INT8 Disk Size: {size_mb:.2f} MB (Limit: 1000 MB)")

# Test in a clean session
sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.inter_op_num_threads = 1
sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
session = ort.InferenceSession(onnx_int8, sess_options, providers=["CPUExecutionProvider"])

wav_path = "/home/syed/PhD/Zindi_BENIN/audio/test/test_000001.wav"
audio, sr = sf.read(wav_path, dtype="float32")
duration = len(audio) / sr
inputs = feature_extractor(audio, sampling_rate=16000, return_tensors="np").input_values

# Warmup
_ = session.run(["logits"], {"input_values": inputs})

t_start = time.perf_counter()
for _ in range(5):
    logits = session.run(["logits"], {"input_values": inputs})[0]
t_end = time.perf_counter()

total_audio = duration * 5
elapsed = t_end - t_start
rtf = elapsed / total_audio
peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

print(f"Elapsed: {elapsed:.2f} s for {total_audio:.2f} s audio")
print(f"ONNX RTF: {rtf:.3f} (Limit: 1.0) -> {'PASS' if rtf <= 1.0 else 'FAIL'}")
print(f"Peak RAM: {peak_ram_mb:.1f} MB (Limit: 2000 MB) -> {'PASS' if peak_ram_mb <= 2000 else 'FAIL'}")
