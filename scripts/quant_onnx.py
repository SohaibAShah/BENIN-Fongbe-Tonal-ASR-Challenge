#!/usr/bin/env python3
import os
import resource
import time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import soundfile as sf
from transformers import Wav2Vec2FeatureExtractor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["ONNXRUNTIME_NUM_THREADS"] = "1"

onnx_fp32 = "/tmp/mms_fp32.onnx"
onnx_int8 = "/tmp/mms_int8.onnx"

print("Quantizing ONNX with op_types_to_quantize=['MatMul', 'Gemm']...")
t0 = time.time()
quantize_dynamic(
    onnx_fp32,
    onnx_int8,
    weight_type=QuantType.QInt8,
    op_types_to_quantize=["MatMul", "Gemm"],
)
t_quant = time.time() - t0
size_mb = os.path.getsize(onnx_int8) / (1024 * 1024)
print(f"Quantization complete in {t_quant:.1f}s!")
print(f"ONNX INT8 Model Disk Size: {size_mb:.2f} MB (Frugality Limit: 1000 MB) -> {'PASS' if size_mb <= 1000 else 'FAIL'}")

# Benchmark Inference in a completely isolated session
print("\nStarting ONNX Runtime Single-Thread CPU Benchmark...")
sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.inter_op_num_threads = 1
sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
session = ort.InferenceSession(onnx_int8, sess_options, providers=["CPUExecutionProvider"])

feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/mms-300m")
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

print(f"Inference Elapsed: {elapsed:.2f} s for {total_audio:.2f} s audio")
print(f"RTF: {rtf:.3f} (Limit: 1.0) -> {'PASS' if rtf <= 1.0 else 'FAIL'}")
print(f"Peak RAM: {peak_ram_mb:.1f} MB (Limit: 2000 MB) -> {'PASS' if peak_ram_mb <= 2000 else 'FAIL'}")
