#!/usr/bin/env python3
"""Environment Verification Script for BENIN Fongbe Tonal ASR."""

import sys

def main():
    try:
        import torch
        import torchaudio
        import transformers
        import onnx
        import onnxruntime
        import soundfile
        import librosa
        import jiwer
        import pandas
        import numpy

        print("=" * 60)
        print("          ENVIRONMENT VERIFICATION PASSED          ")
        print("=" * 60)
        print(f"Python:       {sys.version.split()[0]}")
        print(f"PyTorch:      {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
        print(f"Torchaudio:   {torchaudio.__version__}")
        print(f"Transformers: {transformers.__version__}")
        print(f"ONNX:         {onnx.__version__}")
        print(f"ONNX Runtime: {onnxruntime.__version__}")
        print(f"SoundFile:    {soundfile.__version__}")
        print(f"Librosa:      {librosa.__version__}")
        print("JiWER:        Installed (verified)")
        print(f"Pandas/NumPy: {pandas.__version__} / {numpy.__version__}")
        print("=" * 60)
        print("🚀 ENVIRONMENT IS READY FOR HIGH-PERFORMANCE TRAINING & FRUGAL INFERENCE!")
    except ImportError as e:
        print(f"❌ Import verification failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
