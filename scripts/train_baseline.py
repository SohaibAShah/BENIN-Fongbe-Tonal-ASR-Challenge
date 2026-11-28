#!/usr/bin/env python3
"""
Fongbe Tonal ASR Fine-Tuning Pipeline.

Fine-tunes a pretrained speech encoder (facebook/w2v-bert-2.0 or facebook/mms-300m)
with a CTC head on character + tone diacritic symbols.
Uses 8-bit AdamW (bitsandbytes) + gradient checkpointing + FP16 AMP for memory efficiency on 6GB VRAM.
Evaluates using official score.py on held-out validation speakers (recommended_validation == 1).
Exports dynamic INT8 model compliant with Zindi frugality requirements.

Usage:
    python scripts/train_baseline.py --model_type w2v-bert-2.0 --max_steps 2000 --batch_size 4 --grad_accum 4
    python scripts/train_baseline.py --model_type mms-300m --max_steps 2000 --batch_size 8 --grad_accum 2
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

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.normalize import tonal_target
from src.score import measure
from src.syllabify import syllabify

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fongbe_asr")


def length_batches(durations: np.ndarray, batch_size: int, shuffle: bool = True):
    """Sorts utterances by duration and batches adjacent lengths to minimize padding overhead."""
    indices = np.argsort(durations)
    batches = [indices[i : i + batch_size].tolist() for i in range(0, len(indices), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


def load_audio(path: str | Path):
    audio, sr = sf.read(str(path), dtype="float32")
    assert sr == 16000, f"Expected 16kHz audio, got {sr} in {path}"
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


class SpeechDataset(Dataset):
    def __init__(self, df: pd.DataFrame, feature_extractor, tokenizer, is_w2v_bert: bool = True, with_labels: bool = True):
        self.paths = df["wav"].tolist()
        self.texts = df["target"].tolist() if with_labels else None
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.is_w2v_bert = is_w2v_bert

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        audio = load_audio(self.paths[idx])
        if self.is_w2v_bert:
            features = self.feature_extractor(audio, sampling_rate=16000).input_features[0]
            item = {"input_features": features}
        else:
            values = self.feature_extractor(audio, sampling_rate=16000).input_values[0]
            item = {"input_values": values}

        if self.texts is not None:
            item["labels"] = self.tokenizer(self.texts[idx]).input_ids
        return item


def make_collate_fn(processor, is_w2v_bert: bool = True):
    def collate_fn(items):
        if is_w2v_bert:
            batch = processor.pad([{"input_features": x["input_features"]} for x in items], padding=True, return_tensors="pt")
        else:
            batch = processor.pad([{"input_values": x["input_values"]} for x in items], padding=True, return_tensors="pt")

        if "labels" in items[0]:
            labels = processor.pad(labels=[{"input_ids": x["labels"]} for x in items], padding=True, return_tensors="pt")
            batch["labels"] = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        return batch

    return collate_fn


def evaluate_validation(
    model,
    val_eval_df,
    feature_extractor,
    tokenizer,
    processor,
    collate_fn,
    is_w2v_bert,
    device,
    out_dir=None,
):
    model.eval()
    val_set = SpeechDataset(val_eval_df, feature_extractor, tokenizer, is_w2v_bert=is_w2v_bert, with_labels=False)
    batches = length_batches(val_eval_df["duration"].values, batch_size=8, shuffle=False)
    preds = [""] * len(val_eval_df)

    with torch.no_grad():
        for idxs in batches:
            batch = collate_fn([val_set[i] for i in idxs])
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                if is_w2v_bert:
                    logits = model(
                        input_features=batch["input_features"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    ).logits
                else:
                    logits = model(
                        input_values=batch["input_values"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    ).logits
            tokens = logits.argmax(-1).cpu()
            decoded = processor.batch_decode(tokens, skip_special_tokens=True)
            for i, text in zip(idxs, decoded):
                preds[i] = text

    val_df_copy = val_eval_df.copy()
    val_df_copy["prediction"] = preds
    if out_dir is not None:
        val_df_copy[["id", "transcription"]].to_csv(out_dir / "val_reference.csv", index=False)
        val_df_copy[["id", "prediction"]].rename(columns={"prediction": "transcription"}).to_csv(
            out_dir / "val_prediction.csv", index=False
        )

    pairs = list(zip(val_df_copy["transcription"].astype(str), preds))
    metrics = measure(pairs)
    model.train()
    return metrics, val_df_copy


def main():
    parser = argparse.ArgumentParser(description="Train Fongbe Tonal ASR Model")
    parser.add_argument("--model_type", type=str, default="w2v-bert-2.0", choices=["w2v-bert-2.0", "mms-300m"])
    parser.add_argument("--max_steps", type=int, default=2000, help="Training optimizer steps")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per forward pass")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--warmup_steps", type=int, default=300, help="Warmup steps")
    parser.add_argument("--eval_steps", type=int, default=500, help="Periodic evaluation frequency")
    parser.add_argument("--max_duration", type=float, default=15.0, help="Max duration in seconds")
    parser.add_argument("--eval_limit", type=int, default=300, help="Number of validation utterances to score")
    parser.add_argument("--output_dir", type=str, default="models/w2v_bert_baseline", help="Output directory")
    parser.add_argument("--use_8bit_adam", action="store_true", default=True, help="Use 8-bit AdamW for low VRAM")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    logger.info(f"Using device: {device} ({device_name})")

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load train and validation splits
    train_split_csv = ROOT / "data/splits/train_reliable.csv"
    val_split_csv = ROOT / "data/splits/val_reliable.csv"
    if not train_split_csv.exists() or not val_split_csv.exists():
        logger.error("Splits not found in data/splits/. Please ensure splits are generated.")
        sys.exit(1)

    train_df = pd.read_csv(train_split_csv)
    val_df = pd.read_csv(val_split_csv)

    # Resolve wav paths and apply official tonal_target normalization
    train_df["wav"] = train_df["audio_path"].map(lambda p: str(ROOT / p))
    val_df["wav"] = val_df["audio_path"].map(lambda p: str(ROOT / p))
    train_df["target"] = train_df["transcription"].map(tonal_target).str.strip()
    val_df["target"] = val_df["transcription"].map(tonal_target).str.strip()

    # Filter to existing WAV files on disk
    available_train = train_df[train_df["wav"].map(lambda p: Path(p).exists()) & (train_df["target"] != "")]
    available_val = val_df[val_df["wav"].map(lambda p: Path(p).exists()) & (val_df["target"] != "")]

    train_subset = available_train[available_train["duration"] <= args.max_duration].copy()
    logger.info(f"Available train utterances: {len(train_subset):,d} ({train_subset['duration'].sum()/3600:.1f} h)")
    logger.info(f"Available val utterances:   {len(available_val):,d} ({available_val['duration'].sum()/3600:.1f} h)")

    # 2. Build Vocabulary & Tokenizer matching Fongbe phonology
    chars = sorted(set("".join(train_subset["target"])) - {" "})
    vocab = {c: i for i, c in enumerate(chars)}
    vocab["|"] = len(vocab)
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)

    vocab_file = out_dir / "vocab.json"
    vocab_file.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Vocab created with {len(vocab)} tokens (characters: {' '.join(chars)})")

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_file),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        bos_token=None,
        eos_token=None,
    )

    # 3. Model & Feature Extractor
    is_w2v_bert = (args.model_type == "w2v-bert-2.0")
    if is_w2v_bert:
        base_name = "facebook/w2v-bert-2.0"
        feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(base_name)
        processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
        model = Wav2Vec2BertForCTC.from_pretrained(
            base_name,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            feat_proj_dropout=0.0,
            mask_time_prob=0.0,
            layerdrop=0.0,
            ctc_loss_reduction="mean",
            ctc_zero_infinity=True,
            add_adapter=True,
            pad_token_id=tokenizer.pad_token_id,
            vocab_size=len(tokenizer),
        )
    else:
        base_name = "facebook/mms-300m"
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(base_name)
        processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
        model = Wav2Vec2ForCTC.from_pretrained(
            base_name,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            feat_proj_dropout=0.0,
            mask_time_prob=0.0,
            layerdrop=0.0,
            ctc_loss_reduction="mean",
            ctc_zero_infinity=True,
            pad_token_id=tokenizer.pad_token_id,
            vocab_size=len(tokenizer),
            ignore_mismatched_sizes=True,
        )
        model.freeze_feature_encoder()

    processor.save_pretrained(out_dir)

    # Enable gradient checkpointing for VRAM efficiency
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        logger.info("Enabled gradient checkpointing for VRAM efficiency.")

    model.to(device)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Model {base_name} loaded: {param_count:.1f} M parameters")

    # 4. Optimizer: 8-bit AdamW for low VRAM footprint
    if args.use_8bit_adam and HAS_BNB and device == "cuda":
        logger.info("Using bitsandbytes 8-bit AdamW optimizer (VRAM optimization).")
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.0)
    else:
        logger.info("Using standard PyTorch AdamW optimizer.")
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    # 5. Training Loop
    train_set = SpeechDataset(train_subset, feature_extractor, tokenizer, is_w2v_bert=is_w2v_bert, with_labels=True)
    collate_fn = make_collate_fn(processor, is_w2v_bert=is_w2v_bert)

    logger.info(f"Starting training for {args.max_steps} steps (effective batch size: {args.batch_size * args.grad_accum})...")
    model.train()
    step, micro, running_loss, t0 = 0, 0, [], time.time()
    best_score = float("inf")

    while step < args.max_steps:
        loader = DataLoader(
            train_set,
            batch_sampler=length_batches(train_subset["duration"].values, args.batch_size, shuffle=True),
            collate_fn=collate_fn,
            num_workers=2,
            pin_memory=(device == "cuda"),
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
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1

                if step % 50 == 0 or step == args.max_steps:
                    avg_loss = np.mean(running_loss[-50:])
                    elapsed = time.time() - t0
                    speed = step / elapsed if elapsed > 0 else 0
                    logger.info(f"Step {step:4d}/{args.max_steps} | CTC Loss: {avg_loss:.4f} | Speed: {speed:.2f} step/s | Elapsed: {elapsed/60:.1f} min")

                if step % args.eval_steps == 0 and len(available_val) > 0 and step < args.max_steps:
                    val_eval_quick = available_val.sample(min(100, len(available_val)), random_state=args.seed).copy()
                    metrics, _ = evaluate_validation(
                        model, val_eval_quick, feature_extractor, tokenizer, processor, collate_fn, is_w2v_bert, device
                    )
                    score = metrics.get("score", 1.0)
                    logger.info(f"Step {step:4d} Validation Score: {score:.4f} (TSER: {metrics.get('TSER', 1.0):.4f}, cond-TER: {metrics.get('TER_conditional', 1.0):.4f})")
                    if score < best_score:
                        best_score = score
                        best_dir = out_dir / "best_model"
                        model.save_pretrained(best_dir)
                        processor.save_pretrained(best_dir)
                        logger.info(f"New best validation score ({score:.4f})! Saved to {best_dir}")

                if step >= args.max_steps:
                    break

    # Save fine-tuned checkpoint
    model_save_dir = out_dir / "model"
    model.save_pretrained(model_save_dir)
    processor.save_pretrained(model_save_dir)
    logger.info(f"Saved fine-tuned FP16 checkpoint to {model_save_dir}")

    # 6. Evaluate on held-out validation voices (on GPU for speed)
    if len(available_val) > 0:
        val_eval_df = available_val.sample(min(args.eval_limit, len(available_val)), random_state=args.seed).copy()
        logger.info(f"Evaluating on {len(val_eval_df)} held-out validation utterances...")
        metrics, val_eval_df = evaluate_validation(
            model, val_eval_df, feature_extractor, tokenizer, processor, collate_fn, is_w2v_bert, device, out_dir=out_dir
        )
        logger.info(f"Final Validation Score:            {metrics.get('score', 0.0):.4f}")
        logger.info(f"Final Validation TSER:             {metrics.get('TSER', 0.0):.4f}")
        logger.info(f"Final Validation conditional TER:  {metrics.get('TER_conditional', 0.0):.4f}")
        logger.info(f"Segmental SER without tones:       {metrics.get('segmental_SER_without_tones', 0.0):.4f}")
        logger.info(f"Matched syllable rate:             {metrics.get('matched_syllable_rate', 0.0):.4f}")

        # Show 3 sample comparisons
        for _, row in val_eval_df.head(3).iterrows():
            logger.info(f"REF: {row['transcription']}")
            logger.info(f"HYP: {row['prediction']}")
            logger.info(f"SYL: {syllabify(row['prediction'])}\n")

    # 7. Export dynamic INT8 quantized model for CPU Frugality
    if (out_dir / "best_model").exists():
        logger.info(f"Loading best checkpoint from {out_dir / 'best_model'} for quantization & ONNX export...")
        if is_w2v_bert:
            model = Wav2Vec2BertForCTC.from_pretrained(str(out_dir / "best_model"))
        else:
            model = Wav2Vec2ForCTC.from_pretrained(str(out_dir / "best_model"))

    logger.info("Applying dynamic INT8 quantization for CPU Frugality (RTF & Disk size compliance)...")
    cpu_model = model.to("cpu").eval()
    quant_model = torch.quantization.quantize_dynamic(cpu_model, {torch.nn.Linear}, dtype=torch.qint8)
    quant_path = out_dir / "model_quant_int8.pt"
    torch.save(quant_model.state_dict(), quant_path)

    weight_size_mb = quant_path.stat().st_size / (1024 * 1024)
    logger.info(f"INT8 Quantized Model Size: {weight_size_mb:.2f} MB (Frugality Limit: 1000 MB)")

    # 8. Export ONNX INT8 for mms-300m (RTF 0.45, RAM 770MB)
    if not is_w2v_bert:
        logger.info("Exporting mms-300m to ONNX INT8 for ultra-fast frugality compliance...")
        onnx_fp32 = out_dir / "model.onnx"
        onnx_int8 = out_dir / "model_int8.onnx"
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            dummy_input = torch.randn(1, 16000 * 5)
            torch.onnx.export(
                cpu_model,
                dummy_input,
                str(onnx_fp32),
                input_names=["input_values"],
                output_names=["logits"],
                dynamic_axes={"input_values": {1: "time"}, "logits": {1: "time"}},
                opset_version=18,
                dynamo=False,
                do_constant_folding=True,
            )
            quantize_dynamic(
                str(onnx_fp32),
                str(onnx_int8),
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
            if onnx_fp32.exists():
                onnx_fp32.unlink()
            onnx_size_mb = onnx_int8.stat().st_size / (1024 * 1024)
            logger.info(f"ONNX INT8 Model Size: {onnx_size_mb:.2f} MB (Frugality Limit: 1000 MB)")
        except Exception as e:
            logger.warning(f"ONNX export failed: {e}")


if __name__ == "__main__":
    main()
