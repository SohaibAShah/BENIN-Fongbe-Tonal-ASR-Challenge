#!/usr/bin/env python3
"""
Clean standalone ONNX Runtime inference test measuring true Peak RAM on 1 thread.
"""
import os
import resource
import time
import numpy as np
import onnxruntime as ort
import soundfile as sf

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["ONNXRUNTIME_NUM_THREADS"] = "1"

onnx_int8 = "/tmp/mms_int8.onnx"

sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.inter_op_num_threads = 1
sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
session = ort.InferenceSession(onnx_int8, sess_options, providers=["CPUExecutionProvider"])

wav_path = "/home/syed/PhD/Zindi_BENIN/audio/test/test_000001.wav"
audio, sr = sf.read(wav_path, dtype="float32")
duration = len(audio) / sr

# Normalized float input matching 16kHz
inputs = audio[np.newaxis, :]

# Inference
t_start = time.perf_counter()
for _ in range(5):
    logits = session.run(["logits"], {"input_values": inputs})[0]
t_end = time.perf_counter()

total_audio = duration * 5
elapsed = t_end - t_start
rtf = elapsed / total_audio
peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

print("=" * 50)
print(f"Total audio: {total_audio:.2f} s | Elapsed: {elapsed:.2f} s")
print(f"RTF:      {rtf:.3f} (Limit: 1.0)  -> {'PASS' if rtf <= 1.0 else 'FAIL'}")
print(f"Peak RAM: {peak_ram_mb:.1f} MB (Limit: 2000 MB) -> {'PASS' if peak_ram_mb <= 2000 else 'FAIL'}")
print("=" * 50)
