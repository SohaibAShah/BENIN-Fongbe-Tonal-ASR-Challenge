#!/usr/bin/env python3
"""
Fongbe ASR Training: facebook/w2v-bert-2.0 Fine-Tuning.
State-of-the-art 600M Conformer-CTC backbone for Fongbe Tonal ASR.
Trained on full Train_reliable.csv (100.6 hours) with 8-bit AdamW, FP16 AMP, and gradient checkpointing.
"""

from __future__ import annotations

import shutil
import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

# Force unbuffered stdout/stderr
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    SeamlessM4TFeatureExtractor,
    Wav2Vec2BertForCTC,
    Wav2Vec2BertProcessor,
    Wav2Vec2CTCTokenizer,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from normalize import tonal_target
from src.syllabify import syllabify
from score import measure

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("train_w2v_bert")

BASE_MODEL = "facebook/w2v-bert-2.0"


def load_audio(path: str | Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if sr != 16000:
        raise ValueError(f"Expected 16kHz audio, got {sr} in {path}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


class FongbeSpeechDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root_dir: Path, feature_extractor, tokenizer, is_train: bool = True):
        self.root_dir = root_dir
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.is_train = is_train

        self.paths = df["audio_path"].tolist()
        self.durations = df["duration"].values
        self.targets = df["target"].tolist() if "target" in df.columns else None
        self.ids = df["id"].tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        audio_path = self.root_dir / self.paths[idx]
        audio = load_audio(audio_path)
        features = self.feature_extractor(audio, sampling_rate=16000).input_features[0]
        item = {"input_features": features, "id": self.ids[idx]}
        if self.targets is not None:
            item["labels"] = self.tokenizer(self.targets[idx]).input_ids
        return item


class CollateFn:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, items):
        batch = self.processor.pad(
            [{"input_features": x["input_features"]} for x in items],
            padding=True,
            return_tensors="pt",
        )
        if "labels" in items[0]:
            labels = self.processor.pad(
                labels=[{"input_ids": x["labels"]} for x in items],
                padding=True,
                return_tensors="pt",
            )
            batch["labels"] = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        return batch


def length_sampler(durations: np.ndarray, batch_size: int, shuffle: bool = True):
    """Sort by duration to minimize padding overhead, with optional shuffle."""
    order = np.argsort(durations)
    batches = [order[i : i + batch_size].tolist() for i in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


def evaluate(model, val_loader, tokenizer, val_df, device):
    model.eval()
    id2token = {v: k for k, v in tokenizer.get_vocab().items()}
    pad_id = tokenizer.pad_token_id
    unk_id = tokenizer.unk_token_id

    def ctc_decode(indices):
        res = []
        prev = None
        for idx in indices:
            if idx != prev:
                if idx not in (pad_id, unk_id):
                    tok = id2token.get(idx, "")
                    res.append(" " if tok == "|" else tok)
                prev = idx
        return "".join(res).strip()

    predictions = []
    with torch.no_grad():
        for batch in val_loader:
            input_features = batch["input_features"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
                logits = model(input_features=input_features, attention_mask=attention_mask).logits
            pred_indices = logits.argmax(-1).cpu().numpy()
            for p_idx in pred_indices:
                predictions.append(ctc_decode(p_idx))

    references = val_df["transcription"].tolist()
    # score.py works on PLAIN tone-marked text: its normaliser strips digits, so syllabified text
    # (tones written as digits) would lose every tone. Feed raw predictions here.
    metrics = measure(list(zip(references, predictions)))
    # Leaderboard proxy: WER over syllabify() tokens (tone digits kept), as Zindi computes it.
    from rapidfuzz.distance import Levenshtein
    errs = refs_n = 0
    for r, h in zip(references, predictions):
        rt, ht = syllabify(r).split(), syllabify(h).split()
        errs += Levenshtein.distance(rt, ht)
        refs_n += len(rt)
    metrics["syllable_WER"] = errs / max(1, refs_n)
    model.train()
    return metrics



def atomic_swap(tmp: Path, dst: Path):
    """Replace dst with the fully written tmp dir; dst stays intact until tmp is complete."""
    old = dst.with_name(dst.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if dst.exists():
        dst.rename(old)
    tmp.rename(dst)
    shutil.rmtree(old, ignore_errors=True)

def main():
    parser = argparse.ArgumentParser(description="Fine-tune w2v-bert-2.0 on Fongbe Tonal ASR")
    parser.add_argument("--train_csv", default="data/raw/Train_reliable.csv")
    parser.add_argument("--religious_csv", default=None, help="Optional path to Train_religious.csv")
    parser.add_argument("--uncertain_csv", default=None, help="Optional path to Train_uncertain.csv")
    parser.add_argument("--root", default=".", help="Root directory containing audio/")
    parser.add_argument("--init_from", default=None, help="Optional path to checkpoint directory to initialize weights from")
    parser.add_argument("--output_dir", default="models/w2v_bert_baseline")
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup_steps", type=int, default=300)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--n_val_fast", type=int, default=300)
    parser.add_argument("--max_seconds", type=float, default=15.0)
    parser.add_argument("--mask_time_prob", type=float, default=0.05, help="SpecAugment time masking probability")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--audio_ext", default=None, help="Rewrite audio_path extension, e.g. '.flac'")
    parser.add_argument("--resume_dir", default=None, help="Directory holding a resume_state/ from a previous session")
    parser.add_argument("--save_every", type=int, default=0, help="Save resume state every N optimizer steps (0 = only at stop)")
    parser.add_argument("--time_budget_min", type=float, default=0, help="Stop and save resume state after this many minutes (0 = no limit)")
    parser.add_argument("--skip_final_eval", action="store_true")
    parser.add_argument("--unc_val_csv", default=None, help="Train_uncertain.csv: held-out clips (>max_seconds) form a 2nd fast-val set")
    parser.add_argument("--n_unc_val", type=int, default=150)
    parser.add_argument("--freeze_layers", type=int, default=0, help="Freeze feature projection + the bottom N encoder layers (CPU-friendly)")
    parser.add_argument("--no_grad_ckpt", action="store_true", help="Disable gradient checkpointing (faster on CPU)")
    args = parser.parse_args()

    # Distributed setup (torchrun). Falls back to single process when WORLD_SIZE is unset.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world > 1
    if ddp:
        import datetime
        import torch.distributed as dist
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
        torch.cuda.set_device(local_rank)
    is_main = rank == 0
    if not is_main:
        logger.setLevel(logging.WARNING)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    root_dir = Path(args.root).resolve()

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    amp_on = device.startswith("cuda")
    logger.info(f"Using device: {device} ({torch.cuda.get_device_name(local_rank) if amp_on else 'CPU'}) | world={world}")

    def fix_path(p):
        return str(Path(p).with_suffix(args.audio_ext)) if args.audio_ext else p

    # 1. Load data
    logger.info("Loading dataset...")
    df = pd.read_csv(args.train_csv)
    df["audio_path"] = df["audio_path"].map(fix_path)
    df["target"] = df["transcription"].map(tonal_target).str.strip()
    df["wav_exists"] = df["audio_path"].map(lambda p: (root_dir / p).exists())
    df = df[df["wav_exists"] & (df["target"] != "")]

    # Split: recommended_validation == 0 for train, 1 for validation
    train_df = df[(df["recommended_validation"] == 0) & (df["duration"] <= args.max_seconds)].copy()
    val_df_full = df[df["recommended_validation"] == 1].copy()
    val_df_fast = val_df_full.sample(min(args.n_val_fast, len(val_df_full)), random_state=args.seed).copy()

    if args.religious_csv and Path(args.religious_csv).exists():
        rel_df = pd.read_csv(args.religious_csv)
        rel_df["audio_path"] = rel_df["audio_path"].map(fix_path)
        rel_df["target"] = rel_df["transcription"].map(tonal_target).str.strip()
        rel_df["wav_exists"] = rel_df["audio_path"].map(lambda p: (root_dir / p).exists())
        rel_valid = rel_df[rel_df["wav_exists"] & (rel_df["target"] != "") & (rel_df["duration"] <= args.max_seconds)].copy()
        logger.info(f"Adding Religious training samples: {len(rel_valid):,} ({rel_valid['duration'].sum()/3600:.1f} hours)")
        train_df = pd.concat([train_df, rel_valid], ignore_index=True)

    if args.uncertain_csv and Path(args.uncertain_csv).exists():
        unc_df = pd.read_csv(args.uncertain_csv)
        unc_df["audio_path"] = unc_df["audio_path"].map(fix_path)
        unc_df["target"] = unc_df["transcription"].map(tonal_target).str.strip()
        unc_df["wav_exists"] = unc_df["audio_path"].map(lambda p: (root_dir / p).exists())
        unc_valid = unc_df[unc_df["wav_exists"] & (unc_df["target"] != "") & (unc_df["duration"] <= args.max_seconds)].copy()
        logger.info(f"Adding Uncertain training samples: {len(unc_valid):,} ({unc_valid['duration'].sum()/3600:.1f} hours)")
        train_df = pd.concat([train_df, unc_valid], ignore_index=True)

    if "weight" not in train_df.columns:
        train_df["weight"] = 1.0
    train_df["weight"] = train_df["weight"].fillna(1.0).astype(float)
    logger.info(f"Total Training samples: {len(train_df):,} ({train_df['duration'].sum()/3600:.1f} hours); "
                f"expected per epoch {(train_df['weight'] * train_df['duration']).sum()/3600:.1f} h after weighting")

    # Second fast-val set: photo-description clips longer than max_seconds (never trained on)
    val_df_unc = None
    if args.unc_val_csv and Path(args.unc_val_csv).exists():
        v = pd.read_csv(args.unc_val_csv)
        v["audio_path"] = v["audio_path"].map(fix_path)
        v["target"] = v["transcription"].map(tonal_target).str.strip()
        v = v[(v["duration"] > args.max_seconds) & (v["duration"] <= 25) & (v["target"] != "")]
        v = v[v["audio_path"].map(lambda p: (root_dir / p).exists())]
        val_df_unc = v.sample(min(args.n_unc_val, len(v)), random_state=0).copy()
        logger.info(f"Uncertain fast-val samples: {len(val_df_unc):,}")
    logger.info(f"Full Validation samples: {len(val_df_full):,} ({val_df_full['duration'].sum()/3600:.1f} hours)")
    logger.info(f"Fast Validation samples: {len(val_df_fast):,} utterances")

    # 2. Vocabulary & Tokenizer
    vocab_path = output_dir / "vocab.json"
    if args.init_from and (Path(args.init_from) / "vocab.json").exists():
        shutil.copyfile(Path(args.init_from) / "vocab.json", vocab_path)
        logger.info(f"Loaded existing vocabulary from {args.init_from}/vocab.json")
    else:
        chars = sorted(set("".join(train_df["target"])) - {" "})
        vocab = {c: i for i, c in enumerate(chars)}
        vocab["|"] = len(vocab)
        vocab["[UNK]"] = len(vocab)
        vocab["[PAD]"] = len(vocab)
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)
        logger.info(f"Vocabulary: {len(vocab)} tokens ({' '.join(chars)})")

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        bos_token=None,
        eos_token=None,
    )
    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(args.init_from if args.init_from else BASE_MODEL)
    processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    # 3. Model
    if args.init_from and Path(args.init_from).exists():
        logger.info(f"Initializing model weights from checkpoint: {args.init_from}")
        model = Wav2Vec2BertForCTC.from_pretrained(
            args.init_from,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            feat_proj_dropout=0.0,
            mask_time_prob=args.mask_time_prob,
            layerdrop=0.0,
            ctc_loss_reduction="mean",
            ctc_zero_infinity=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    else:
        logger.info(f"Instantiating {BASE_MODEL} with CTC Adapter...")
        model = Wav2Vec2BertForCTC.from_pretrained(
            BASE_MODEL,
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
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.freeze_layers > 0:
        for p_ in model.wav2vec2_bert.feature_projection.parameters():
            p_.requires_grad = False
        for layer in model.wav2vec2_bert.encoder.layers[: args.freeze_layers]:
            for p_ in layer.parameters():
                p_.requires_grad = False
        if getattr(model.wav2vec2_bert, "masked_spec_embed", None) is not None:
            model.wav2vec2_bert.masked_spec_embed.requires_grad = False
    n_train = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
    logger.info(f"Trainable params: {n_train/1e6:.1f}M (freeze_layers={args.freeze_layers})")
    model = model.to(device)
    raw_model = model
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # 4. Datasets and Loaders
    train_dataset = FongbeSpeechDataset(train_df, root_dir, feature_extractor, tokenizer, is_train=True)
    val_dataset_fast = FongbeSpeechDataset(val_df_fast, root_dir, feature_extractor, tokenizer, is_train=False)
    val_loader_unc = None
    if val_df_unc is not None:
        val_loader_unc = DataLoader(FongbeSpeechDataset(val_df_unc, root_dir, feature_extractor, tokenizer, is_train=False),
                                    batch_size=1, shuffle=False, collate_fn=CollateFn(processor), num_workers=args.num_workers)
    val_dataset_full = FongbeSpeechDataset(val_df_full, root_dir, feature_extractor, tokenizer, is_train=False)

    collate_fn = CollateFn(processor)
    val_loader_fast = DataLoader(
        val_dataset_fast,
        batch_size=8,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
    )
    val_loader_full = DataLoader(
        val_dataset_full,
        batch_size=8,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
    )

    # 5. Optimizer (AdamW 8-bit for VRAM efficiency)
    trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
    try:
        if not amp_on:
            raise RuntimeError("8-bit AdamW is GPU-only")
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
        logger.info("Using bitsandbytes AdamW8bit optimizer.")
    except Exception:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
        logger.info("Using standard AdamW optimizer.")

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on)

    # 6. Training Loop
    logger.info(f"Starting training for {args.max_steps} steps (Effective batch size: {args.batch_size * args.grad_accum})...")
    step = 0
    micro = 0
    running_loss = []
    best_val_score = float("inf")
    t0 = time.time()

    # Resume from a previous session
    resume_src = Path(args.resume_dir) / "resume_state" if args.resume_dir else None
    for name in ("resume_state", "best_model"):  # recover from a disconnect between the two renames of atomic_swap
        if args.resume_dir and not (Path(args.resume_dir) / name).exists() and (Path(args.resume_dir) / f"{name}.old").exists():
            (Path(args.resume_dir) / f"{name}.old").rename(Path(args.resume_dir) / name)
    if resume_src and (resume_src / "trainer_state.pt").exists():
        from safetensors.torch import load_file
        raw_model.load_state_dict(load_file(str(resume_src / "model.safetensors"), device="cpu"), strict=False)
        st = torch.load(resume_src / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        step = st["step"]
        best_val_score = st["best_val_score"]
        logger.info(f"Resumed from {resume_src} at step {step} (best fast val {best_val_score:.4f})")
        if (Path(args.resume_dir) / "best_model").exists() and not (output_dir / "best_model").exists():
            shutil.copytree(Path(args.resume_dir) / "best_model", output_dir / "best_model")
    epoch = step  # varies the shuffle after a resume

    def save_resume_state():
        if not is_main:
            return
        dst = output_dir / "resume_state"
        tmp = output_dir / "resume_state.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        raw_model.save_pretrained(tmp)
        torch.save(
            {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
             "step": step, "best_val_score": best_val_score},
            tmp / "trainer_state.pt",
        )
        atomic_swap(tmp, dst)  # a disconnect mid-write (e.g. Colab -> Google Drive) never corrupts the last good state
        logger.info(f"Saved resume state at step {step} to {dst}")

    def budget_hit():
        hit = args.time_budget_min > 0 and (time.time() - t0) / 60 > args.time_budget_min
        if ddp:
            flag = torch.tensor([1.0 if hit else 0.0], device=device)
            dist.broadcast(flag, 0)
            hit = bool(flag.item())
        return hit

    stopped_early = False
    model.train()
    while step < args.max_steps and not stopped_early:
        rng = random.Random(args.seed + epoch)
        epoch += 1
        # weighted inclusion: a clip with weight w is used in this epoch with probability w
        keep = np.flatnonzero(np.random.RandomState(args.seed + epoch).random_sample(len(train_df)) < train_df["weight"].values)
        order = keep[np.argsort(train_df["duration"].values[keep])]
        train_batches = [order[i : i + args.batch_size].tolist() for i in range(0, len(order), args.batch_size)]
        rng.shuffle(train_batches)
        if ddp:
            n = len(train_batches) // world * world
            train_batches = train_batches[rank:n:world]
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batches,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
        )

        for batch in train_loader:
            input_features = batch["input_features"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            sync_now = (micro + 1) % args.grad_accum == 0
            import contextlib
            ctx = model.no_sync() if (ddp and not sync_now) else contextlib.nullcontext()
            with ctx:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_on):
                    outputs = model(input_features=input_features, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss / args.grad_accum
                scaler.scale(loss).backward()
            running_loss.append(loss.item() * args.grad_accum)
            micro += 1

            if micro % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1

                if step % 10 == 0:
                    avg_loss = np.mean(running_loss[-10:])
                    lr_curr = scheduler.get_last_lr()[0]
                    elapsed_min = (time.time() - t0) / 60
                    logger.info(f"Step {step:4d}/{args.max_steps} | CTC Loss: {avg_loss:.4f} | LR: {lr_curr:.2e} | Elapsed: {elapsed_min:.1f}m")

                if step % args.eval_steps == 0 and is_main:
                    logger.info(f"Running periodic fast evaluation ({len(val_df_fast)} items)...")
                    val_metrics = evaluate(raw_model, val_loader_fast, tokenizer, val_df_fast, device)
                    score = val_metrics["score"]
                    tser = val_metrics["TSER"]
                    terc = val_metrics["TER_conditional"]
                    logger.info(f"🔥 Step {step} Validation | Score: {score:.4f} | TSER: {tser:.4f} | cond-TER: {terc:.4f} | syllable-WER: {val_metrics['syllable_WER']:.4f}")
                    if val_loader_unc is not None:
                        um = evaluate(raw_model, val_loader_unc, tokenizer, val_df_unc, device)
                        logger.info(f"🔥 Step {step} Uncertain-val | Score: {um['score']:.4f} | syllable-WER: {um['syllable_WER']:.4f}")
                        score = 0.5 * (score + um["score"])  # select on both domains
                        logger.info(f"🔥 Step {step} Combined selection score: {score:.4f}")

                    if score < best_val_score:
                        best_val_score = score
                        best_dir = output_dir / "best_model"
                        tmp_best = output_dir / "best_model.tmp"
                        shutil.rmtree(tmp_best, ignore_errors=True)
                        raw_model.save_pretrained(tmp_best)
                        processor.save_pretrained(tmp_best)
                        tokenizer.save_pretrained(tmp_best)
                        atomic_swap(tmp_best, best_dir)
                        logger.info(f"⭐ New Best Model! Fast Val Score: {score:.4f}. Checkpoint saved to {best_dir}")

                if ddp and step % args.eval_steps == 0:
                    dist.barrier()

                if args.save_every and step % args.save_every == 0:
                    save_resume_state()

                if step >= args.max_steps:
                    break

                if budget_hit():
                    stopped_early = True
                    break

    status = {"step": step, "max_steps": args.max_steps, "done": step >= args.max_steps, "best_fast_val": best_val_score}
    if not status["done"]:
        save_resume_state()
        if is_main:
            (output_dir / "status.json").write_text(json.dumps(status, indent=2))
        logger.info(f"Time budget reached at step {step}/{args.max_steps}; resume state saved. Re-run with --resume_dir.")
        if ddp:
            dist.barrier()
            dist.destroy_process_group()
        return

    if is_main:
        # Save final model
        raw_model.save_pretrained(output_dir / "final_model")
        processor.save_pretrained(output_dir / "final_model")
        tokenizer.save_pretrained(output_dir / "final_model")
        if not args.skip_final_eval:
            logger.info("Running final full validation across all held-out speakers...")
            full_metrics = evaluate(raw_model, val_loader_full, tokenizer, val_df_full, device)
            logger.info(f"🏆 Final Full Validation | Score: {full_metrics['score']:.4f} | TSER: {full_metrics['TSER']:.4f} | cond-TER: {full_metrics['TER_conditional']:.4f}")
            status["full_val"] = full_metrics
        (output_dir / "status.json").write_text(json.dumps(status, indent=2, default=float))
        logger.info(f"All training completed! Best Fast Val: {best_val_score:.4f} | Status: {status}")
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
