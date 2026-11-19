"""
ASR Model Initialization & Fine-Tuning Utilities.

Supports Meta MMS (Wav2Vec2 architecture) with customized Fongbe CTC vocabulary heads.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import torch
from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

logger = logging.getLogger(__name__)

DEFAULT_PRETRAINED_MODEL = "facebook/mms-300m"


def build_processor(vocab: Dict[str, int], save_dir: Path | str | None = None) -> Wav2Vec2Processor:
    """
    Constructs a Wav2Vec2Processor using a custom Fongbe vocabulary.
    """
    vocab_dir = Path(save_dir or "configs/vocab")
    vocab_dir.mkdir(parents=True, exist_ok=True)
    vocab_file = vocab_dir / "vocab.json"

    import json
    with open(vocab_file, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_file),
        unk_token="<unk>",
        pad_token="<pad>",
        word_delimiter_token="|",
        bos_token="<s>",
        eos_token="</s>",
    )

    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16000,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )

    processor = Wav2Vec2Processor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )

    if save_dir:
        processor.save_pretrained(str(save_dir))

    return processor


def load_mms_for_ctc(
    pretrained_model_name: str = DEFAULT_PRETRAINED_MODEL,
    vocab_size: int = 40,
    freeze_feature_encoder: bool = True,
) -> Wav2Vec2ForCTC:
    """
    Loads pretrained MMS model and reinitializes the CTC classification head
    with the target Fongbe vocabulary dimension.
    """
    logger.info(f"Loading base model: {pretrained_model_name} (vocab_size={vocab_size})")

    model = Wav2Vec2ForCTC.from_pretrained(
        pretrained_model_name,
        attention_dropout=0.1,
        hidden_dropout=0.1,
        feat_proj_dropout=0.0,
        mask_time_prob=0.05,
        layerdrop=0.1,
        ctc_loss_reduction="mean",
        pad_token_id=0,
        vocab_size=vocab_size,
        ignore_mismatched_sizes=True,
    )

    if freeze_feature_encoder:
        logger.info("Freezing CNN feature encoder layers to stabilize training...")
        model.freeze_feature_encoder()

    return model
