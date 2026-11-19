"""
PyTorch Audio Dataset & Data Collators for Fongbe ASR.

Handles audio loading (soundfile/torchaudio), 16kHz mono resampling,
text tokenization, and dynamic sequence padding for CTC loss.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset
from transformers import Wav2Vec2Processor

from src.syllabify import syllabify

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000


def load_and_resample_audio(audio_path: str | Path, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Loads an audio file, converts to mono, and resamples to target sample rate."""
    audio_path = str(audio_path)
    try:
        waveform, sr = torchaudio.load(audio_path)
    except Exception:
        # Fallback to soundfile
        data, sr = sf.read(audio_path)
        waveform = torch.tensor(data, dtype=torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.t()

    # Convert multi-channel to mono
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # Resample if needed
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)

    return waveform.squeeze(0).numpy()


class FongbeASRDataset(Dataset):
    """
    Dataset representing pairs of (audio_path, transcription).
    Automatically normalizes transcriptions using syllabify().
    """

    def __init__(
        self,
        audio_paths: List[str | Path],
        transcriptions: List[str] | None = None,
        processor: Wav2Vec2Processor | None = None,
        max_duration_sec: float = 30.0,
        min_duration_sec: float = 0.5,
    ):
        self.audio_paths = audio_paths
        self.transcriptions = transcriptions
        self.processor = processor
        self.max_samples = int(max_duration_sec * TARGET_SAMPLE_RATE)
        self.min_samples = int(min_duration_sec * TARGET_SAMPLE_RATE)

    def __len__(self) -> int:
        return len(self.audio_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        audio_path = self.audio_paths[idx]
        audio_array = load_and_resample_audio(audio_path)

        # Enforce duration bounds if necessary
        if len(audio_array) > self.max_samples:
            audio_array = audio_array[: self.max_samples]

        item: Dict[str, Any] = {
            "input_values": audio_array,
            "audio_path": str(audio_path),
        }

        if self.transcriptions is not None:
            raw_text = self.transcriptions[idx]
            # Syllabify and map tones to digits
            syllabified_text = syllabify(raw_text)
            item["target_text"] = syllabified_text

            if self.processor is not None:
                labels = self.processor(text=syllabified_text).input_ids
                item["labels"] = labels

        return item


@dataclass
class DataCollatorCTCWithPadding:
    """
    Data collator that dynamically pads inputs and labels to the batch max length.
    """

    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": feature["input_values"]} for feature in features]

        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt",
        )

        if "labels" in features[0]:
            label_features = [{"input_ids": feature["labels"]} for feature in features]
            labels_batch = self.processor.pad(
                labels=label_features,
                padding=self.padding,
                return_tensors="pt",
            )
            # Mask padding with -100 so CTC loss ignores it
            labels = labels_batch["input_ids"].masked_fill(
                labels_batch.attention_mask.ne(1), -100
            )
            batch["labels"] = labels

        return batch
