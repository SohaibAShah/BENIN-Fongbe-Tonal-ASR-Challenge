#!/usr/bin/env python3
"""
Training Pipeline for BENIN Fongbe Tonal ASR Challenge.

Fine-tunes Meta MMS-300M (or MMS-1B) with custom CTC vocabulary,
evaluating with Weighted Syllable WER on validation folds.

Usage:
    python scripts/train.py --train_csv data/raw/Train.csv --audio_dir data/raw/train_audio
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import (
    Trainer,
    TrainingArguments,
)

from src.dataset import DataCollatorCTCWithPadding, FongbeASRDataset
from src.metrics import compute_weighted_syllable_wer
from src.model import build_processor, load_mms_for_ctc
from src.syllabify import syllabify
from src.tokenizer import extract_vocab_from_corpus, save_vocab

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fongbe_train")


def compute_metrics_fn(pred, processor):
    pred_logits = pred.predictions
    pred_ids = np.argmax(pred_logits, axis=-1)

    pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.batch_decode(pred_ids)
    label_str = processor.batch_decode(pred.label_ids, group_tokens=False)

    # Compute Weighted Syllable WER
    wer = compute_weighted_syllable_wer(references=label_str, hypotheses=pred_str)
    return {"weighted_syllable_wer": wer}


def main():
    parser = argparse.ArgumentParser(description="Train Fongbe Tonal ASR Model")
    parser.add_argument("--train_csv", type=str, default="data/raw/Train.csv", help="Path to Train.csv")
    parser.add_argument("--audio_dir", type=str, default="data/raw/train_audio", help="Directory of train audio")
    parser.add_argument("--output_dir", type=str, default="models/mms300m_baseline", help="Checkpoint save directory")
    parser.add_argument("--base_model", type=str, default="facebook/mms-300m", help="Pretrained HuggingFace model")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Per device train batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--val_split", type=float, default=0.1, help="Validation fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    train_csv = Path(args.train_csv)
    if not train_csv.exists():
        logger.error(f"Train CSV not found at {train_csv}. Please wait for competition launch or supply dataset.")
        sys.exit(1)

    df = pd.read_csv(train_csv)
    logger.info(f"Loaded {len(df)} samples from {train_csv}.")

    # Identify audio and text columns
    text_col = "Transcription" if "Transcription" in df.columns else "target"
    audio_col = "Audio" if "Audio" in df.columns else "path"

    # Pre-syllabify sample texts to build exact Fongbe vocabulary
    logger.info("Extracting Fongbe character & tone vocabulary...")
    sample_texts = [syllabify(str(t)) for t in df[text_col].dropna().tolist()]
    vocab = extract_vocab_from_corpus(sample_texts)

    vocab_dir = Path("configs/vocab")
    vocab_file = vocab_dir / "vocab.json"
    save_vocab(vocab, vocab_file)
    logger.info(f"Fongbe Vocabulary size: {len(vocab)} tokens. Saved to {vocab_file}.")

    # Build processor
    processor = build_processor(vocab, save_dir=vocab_dir)

    # Train / Val Split
    train_df, val_df = train_test_split(df, test_size=args.val_split, random_state=args.seed)
    logger.info(f"Split data: {len(train_df)} train, {len(val_df)} validation.")

    audio_dir = Path(args.audio_dir)
    train_paths = [audio_dir / str(f) if (audio_dir / str(f)).exists() else audio_dir / f"{f}.wav" for f in train_df[audio_col]]
    val_paths = [audio_dir / str(f) if (audio_dir / str(f)).exists() else audio_dir / f"{f}.wav" for f in val_df[audio_col]]

    train_dataset = FongbeASRDataset(train_paths, train_df[text_col].tolist(), processor=processor)
    val_dataset = FongbeASRDataset(val_paths, val_df[text_col].tolist(), processor=processor)

    data_collator = DataCollatorCTCWithPadding(processor=processor, padding=True)

    # Load MMS model
    model = load_mms_for_ctc(
        pretrained_model_name=args.base_model,
        vocab_size=len(vocab),
        freeze_feature_encoder=True,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        group_by_length=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=args.epochs,
        fp16=torch.cuda.is_available(),
        learning_rate=args.lr,
        warmup_steps=500,
        save_total_limit=2,
        metric_for_best_model="weighted_syllable_wer",
        greater_is_better=False,
        load_best_model_at_end=True,
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        data_collator=data_collator,
        args=training_args,
        compute_metrics=lambda p: compute_metrics_fn(p, processor),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=processor.feature_extractor,
    )

    logger.info("Starting training loop...")
    trainer.train()

    # Save final best model & processor
    final_dir = Path(args.output_dir) / "best_model"
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    logger.info(f"Training complete! Best model saved to {final_dir}.")


if __name__ == "__main__":
    main()
