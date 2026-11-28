import torch
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

model_id = "facebook/w2v-bert-2.0"
print(f"Loading {model_id}...")
feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(model_id)
print("Feature extractor loaded successfully!")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device name: {torch.cuda.get_device_name(0)}")
    print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
