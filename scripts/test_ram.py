#!/usr/bin/env python3
"""
Test direct inference RAM on single CPU core.
"""
import os
import resource
import time
import soundfile as sf
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

os.environ["OMP_NUM_THREADS"] = "1"
torch.set_num_threads(1)

t0 = time.perf_counter()
base_name = "facebook/mms-300m"
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(base_name)

# Create skeletal quantized model and load state dict directly
with torch.no_grad():
    # Instantiate in float16/int8 or dynamically quantize
    model = Wav2Vec2ForCTC.from_pretrained(base_name, vocab_size=37, ignore_mismatched_sizes=True, torch_dtype=torch.float16)
    quant_model = torch.quantization.quantize_dynamic(model.float(), {torch.nn.Linear}, dtype=torch.qint8)
    quant_model.load_state_dict(torch.load("/tmp/mms_300m_quant.pt", weights_only=True))
    quant_model.eval()

# Del intermediate
del model
import gc
gc.collect()

wav_path = "/home/syed/PhD/Zindi_BENIN/audio/test/test_000001.wav"
audio, sr = sf.read(wav_path, dtype="float32")
inputs = feature_extractor(audio, sampling_rate=16000, return_tensors="pt")

with torch.no_grad():
    out = quant_model(inputs.input_values)

peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f"Peak RAM during inference: {peak_ram_mb:.1f} MB (Limit: 2000 MB) -> {'PASS' if peak_ram_mb <= 2000 else 'FAIL'}")
