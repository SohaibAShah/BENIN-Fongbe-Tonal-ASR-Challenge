#!/usr/bin/env python3
"""
Benchmark mms-300m on single CPU thread for Zindi Frugality compliance.
"""
import os
import resource
import time
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer

# Force single thread
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["ONNXRUNTIME_NUM_THREADS"] = "1"
torch.set_num_threads(1)
if hasattr(torch, "set_num_interop_threads"):
    torch.set_num_interop_threads(1)

print("Loading base mms-300m...")
t0 = time.time()
base_name = "facebook/mms-300m"
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(base_name)
model = Wav2Vec2ForCTC.from_pretrained(base_name, vocab_size=37, ignore_mismatched_sizes=True).eval()

# Quantize linear layers
print("Applying dynamic INT8 quantization...")
quant_model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
torch.save(quant_model.state_dict(), "/tmp/mms_300m_quant.pt")
size_mb = os.path.getsize("/tmp/mms_300m_quant.pt") / (1024 * 1024)
print(f"INT8 Model Disk Size: {size_mb:.2f} MB (Limit: 1000 MB)")

# Test inference on audio
wav_path = "/home/syed/PhD/Zindi_BENIN/audio/test/test_000001.wav"
audio, sr = sf.read(wav_path, dtype="float32")
duration = len(audio) / sr
print(f"Test audio duration: {duration:.2f} s")

# Warmup
inputs = feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
_ = quant_model(inputs.input_values)

# Timed inference
t_start = time.perf_counter()
with torch.no_grad():
    for _ in range(5):
        logits = quant_model(inputs.input_values).logits
t_end = time.perf_counter()

total_audio = duration * 5
elapsed = t_end - t_start
rtf = elapsed / total_audio
peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

print(f"Elapsed: {elapsed:.2f} s for {total_audio:.2f} s audio")
print(f"RTF: {rtf:.3f} (Limit: 1.0) -> {'PASS' if rtf <= 1.0 else 'FAIL'}")
print(f"Peak RAM: {peak_ram_mb:.1f} MB (Limit: 2000 MB) -> {'PASS' if peak_ram_mb <= 2000 else 'FAIL'}")
