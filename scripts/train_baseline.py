#!/usr/bin/env python3
"""
Fongbe ASR Baseline Fine-Tuning Pipeline.

Fine-tunes a pretrained speech encoder (default: facebook/w2v-bert-2.0 or facebook/mms-300m)
with a CTC head on character + tone symbols.
Evaluates using official score.py on held-out validation speakers (recommended_validation == 1).
Exports dynamic INT8 model compliant with Zindi frugality requirements.

Usage:
    python scripts/train_baseline.py --model_type w2v-bert-2.0 --max_steps 2000
    python scripts/train_baseline.py --model_type mms-300m --max_steps 2000
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    SeamlessM4TFeatureExtractor,
    Wav2Vec2BertForCTC,
    Wav2Vec2BertProcessor,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.normalize import tonal_target
from src.score import score
from src.syllabify import syllabify

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fongbe_baseline")


def length_batches(durations: np.ndarray, batch_size: int, shuffle: bool = True):
    """Sorts utterances by duration and batches adjacent lengths to minimize padding overhead."""
    indices = np.argsort(durations)
    batches = [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


class AudioDataset(Dataset):
    def __init__(self, df: pd.DataFrame, with_labels: bool = True):
        self.paths = df["wav"].tolist()
        self.texts = df["target"].tolist() if with_labels else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        item = {"audio": audio, "path": path}
        if self.texts is not None:
            item["text"] = self.texts[idx]
        return item


def collate_factory(processor, is_w2v_bert: bool = True):
    def collate_fn(batch):
        audios = [b["audio"] for b in batch]
        if is_w2v_bert:
            inputs = processor(audios, sampling_rate=16000, return_tensors="pt")
            out = {
                "input_features": inputs.input_features,
                "attention_mask": inputs.attention_mask,
            }
        else:
            inputs = processor(audios, sampling_rate=16000, padding=True, return_tensors="pt")
            out = {
                "input_values": inputs.input_values,
                "attention_mask": inputs.attention_mask,
            }

        if "text" in batch[0]:
            labels = processor.tokenizer(
                [b["text"] for b in batch],
                padding=True,
                return_tensors="pt",
            ).input_ids
            # Mask padding token with -100 for CTC loss
            pad_id = processor.tokenizer.pad_token_id
            labels = labels.masked_fill(labels == pad_id, -100)
            out["labels"] = labels

        return out

    return collate_fn


def main():
    parser = argparse.ArgumentParser(description="Train Fongbe Tonal ASR Baseline")
    parser.add_argument("--model_type", type=str, default="w2v-bert-2.0", choices=["w2v-bert-2.0", "mms-300m"])
    parser.add_argument("--max_steps", type=int, default=2000, help="Training steps")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per forward pass")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--warmup_steps", type=int, default=300, help="Warmup steps")
    parser.add_argument("--max_duration", type=float, default=15.0, help="Max duration in seconds")
    parser.add_argument("--output_dir", type=str, default="models/baseline", help="Output directory")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load train and validation splits
    train_split_csv = ROOT / "data/splits/train_reliable.csv"
    val_split_csv = ROOT / "data/splits/val_reliable.csv"
    if not train_split_csv.exists():
        logger.error(f"Missing {train_split_csv}. Please run scripts/prepare_splits.py first.")
        sys.exit(1)

    train_df = pd.read_csv(train_split_csv)
    val_df = pd.read_csv(val_split_csv)

    # Add resolved wav path
    train_df["wav"] = train_df["audio_path"].map(lambda p: str(ROOT / p))
    val_df["wav"] = val_df["audio_path"].map(lambda p: str(ROOT / p))

    # Filter to only existing WAV files on disk
    available_train = train_df[train_df["wav"].map(lambda p: Path(p).exists()) & (train_df["target"].str.strip() != "")]
    available_val = val_df[val_df["wav"].map(lambda p: Path(p).exists()) & (val_df["target"].str.strip() != "")]

    logger.info(f"Available train utterances with audio: {len(available_train):,d} ({available_train['duration'].sum()/3600:.1f} h)")
    logger.info(f"Available val utterances with audio:   {len(available_val):,d} ({available_val['duration'].sum()/3600:.1f} h)")

    if len(available_train) == 0:
        logger.error("No training audio files found on disk yet. Please allow audio download to complete.")
        sys.exit(1)

    # Filter by duration
    train_subset = available_train[available_train["duration"] <= args.max_duration].copy()

    # 2. Vocabulary & Tokenizer
    vocab_path = ROOT / "configs/vocab/vocab.json"
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    # Format vocab for Wav2Vec2CTCTokenizer
    # Tokens: characters, '|' for space, '[UNK]' and '[PAD]'
    chars = sorted([c for c in vocab.keys() if c not in ["<pad>", "<s>", "</s>", "<unk>", "|"]])
    ctc_vocab = {c: i for i, c in enumerate(chars)}
    ctc_vocab["|"] = len(ctc_vocab)
    ctc_vocab["[UNK]"] = len(ctc_vocab)
    ctc_vocab["[PAD]"] = len(ctc_vocab)

    vocab_file = out_dir / "vocab.json"
    vocab_file.write_text(json.dumps(ctc_vocab, ensure_ascii=False, indent=2))

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_file),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        bos_token=None,
        eos_token=None,
    )

    # 3. Model & Processor selection
    is_w2v_bert = (args.model_type == "w2v-bert-2.0")
    if is_w2v_bert:
        base_name = "facebook/w2v-bert-2.0"
        feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(base_name)
        processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
        model = Wav2Vec2BertForCTC.from_pretrained(
            base_name,
            vocab_size=len(ctc_vocab),
            pad_token_id=ctc_vocab["[PAD]"],
            ctc_loss_reduction="mean",
        )
    else:
        base_name = "facebook/mms-300m"
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(base_name)
        processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
        model = Wav2Vec2ForCTC.from_pretrained(
            base_name,
            vocab_size=len(ctc_vocab),
            pad_token_id=ctc_vocab["[PAD]"],
            ctc_loss_reduction="mean",
            ignore_mismatched_sizes=True,
        )
        model.freeze_feature_encoder()

    processor.save_pretrained(out_dir)

    # Enable gradient checkpointing to comfortably fit in 6GB VRAM
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        logger.info("Enabled gradient checkpointing for VRAM efficiency.")

    model.to(device)

    # 4. DataLoaders
    train_set = AudioDataset(train_subset, with_labels=True)
    collate = collate_factory(processor, is_w2v_bert=is_w2v_bert)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    # 5. Training Loop
    logger.info(f"Starting training for {args.max_steps} steps (effective batch size: {args.batch_size * args.grad_accum})...")
    model.train()
    step, micro, running_loss, t0 = 0, 0, [], time.time()

    while step < args.max_steps:
        loader = DataLoader(
            train_set,
            batch_sampler=length_batches(train_subset["duration"].values, args.batch_size, shuffle=True),
            collate_fn=collate,
            num_workers=2,
        )
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                loss = model(**batch).loss / args.grad_accum

            scaler.scale(loss).backward()
            running_loss.append(loss.item() * args.grad_accum)
            micro += 1

            if micro % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                step += 1

                if step % 50 == 0 or step == args.max_steps:
                    avg_loss = np.mean(running_loss[-50:])
                    elapsed = time.time() - t0
                    steps_per_sec = step / elapsed if elapsed > 0 else 0
                    logger.info(f"Step {step:4d}/{args.max_steps} | CTC Loss: {avg_loss:.4f} | Speed: {steps_per_sec:.2f} step/s")

                if step >= args.max_steps:
                    break

    # Save FP32 Model
    model.save_pretrained(out_dir)
    logger.info(f"Saved fine-tuned model checkpoint to {out_dir}")

    # 6. Quantize model for Frugality Compliance (INT8)
    logger.info("Applying dynamic INT8 quantization for CPU frugality compliance...")
    cpu_model = model.to("cpu").eval()
    quant_model = torch.quantization.quantize_dynamic(cpu_model, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save(quant_model.state_dict(), out_dir / "model_quant_int8.pt")
    
    # Audit disk size
    weight_size_mb = (out_dir / "model_quant_int8.pt").stat().st_size / (1024 * 1024)
    logger.info(f"Dynamic INT8 Weights Size: {weight_size_mb:.2f} MB (Limit: 1000 MB)")

    # 7. Validation Evaluation (if validation audio is available)
    if len(available_val) > 0:
        logger.info(f"Evaluating on {len(available_val)} held-out validation utterances...")
        val_set = AudioDataset(available_val, with_labels=False)
        val_loader = DataLoader(val_set, batch_size=8, collate_fn=collate, shuffle=False)
        
        preds = []
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    logits = model(**batch).logits
                token_ids = logits.argmax(-1).cpu()
                decoded = processor.batch_decode(token_ids, skip_special_tokens=True)
                preds.extend(decoded)

        # Build validation evaluation CSVs for official score.py
        val_eval_df = available_val.copy()
        val_eval_df["prediction"] = preds
        ref_csv = out_dir / "val_reference.csv"
        pred_csv = out_dir / "val_predictions.csv"
        
        val_eval_df[["id", "transcription"]].to_csv(ref_csv, index=False)
        val_eval_df[["id", "prediction"]].rename(columns={"prediction": "transcription"}).to_csv(pred_csv, index=False)
        
        metrics = score(ref_csv, pred_csv)
        logger.info(f"🏆 Validation TSER (Syllable WER): {metrics.get('TSER', 0.0):.4f}")
        logger.info(f"   Tone Error Rate (TER):         {metrics.get('TER', 0.0):.4f}")


if __name__ == "__main__":
    main()
