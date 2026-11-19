#!/usr/bin/env python3
"""
Frugal Offline Inference & Submission Generation Script.

Enforces:
1. Single CPU thread inference (intra_op_num_threads=1, inter_op_num_threads=1)
2. Offline mode (no GPU or network calls)
3. Syllabification of predictions via syllabify()
4. Generates Zindi-compliant submission CSV

Usage:
    python scripts/predict.py \
        --model_path models/onnx_quant/model_int8.onnx \
        --vocab_path configs/vocab/vocab.json \
        --test_csv data/raw/Test.csv \
        --audio_dir data/raw/test_audio \
        --output submissions/sub_baseline_mms300m_int8.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort
import pandas as pd
from tqdm import tqdm

from src.dataset import load_and_resample_audio
from src.syllabify import syllabify
from src.tokenizer import load_vocab

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fongbe_predict")


class CTCDecoder:
    """Greedy CTC decoder collapsing repeats and blank tokens."""

    def __init__(self, vocab: Dict[str, int]):
        self.id_to_char = {v: k for k, v in vocab.items()}
        self.pad_token_id = vocab.get("<pad>", 0)

    def decode_greedy(self, logits: np.ndarray) -> str:
        # logits shape: [seq_len, vocab_size]
        best_tokens = np.argmax(logits, axis=-1)

        # Collapse repeats and remove blanks
        collapsed: List[str] = []
        prev_token = None
        for token_id in best_tokens:
            if token_id != prev_token:
                if token_id != self.pad_token_id:
                    char = self.id_to_char.get(token_id, "")
                    if char in ["<s>", "</s>", "<unk>"]:
                        pass
                    elif char == "|":
                        collapsed.append(" ")
                    else:
                        collapsed.append(char)
                prev_token = token_id

        return "".join(collapsed).strip()


def run_inference(
    onnx_model_path: Path,
    vocab_path: Path,
    test_df: pd.DataFrame,
    audio_dir: Path,
    id_col: str = "ID",
    path_col: str = "Audio",
) -> pd.DataFrame:
    # Enforce strict single-thread CPU execution
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    logger.info(f"Loading quantized ONNX model from {onnx_model_path}...")
    session = ort.InferenceSession(str(onnx_model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    vocab = load_vocab(vocab_path)
    decoder = CTCDecoder(vocab)

    results = []
    total_audio_duration = 0.0
    total_inference_time = 0.0

    logger.info(f"Starting inference on {len(test_df)} test samples...")
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Inference"):
        sample_id = row[id_col]
        audio_name = str(row[path_col])

        # Resolve path
        audio_path = audio_dir / audio_name
        if not audio_path.exists() and not audio_name.endswith((".wav", ".mp3")):
            audio_path = audio_dir / f"{audio_name}.wav"

        if not audio_path.exists():
            logger.warning(f"Audio file not found: {audio_path}. Producing empty transcription.")
            results.append({id_col: sample_id, "Target": ""})
            continue

        audio_arr = load_and_resample_audio(audio_path)
        dur = len(audio_arr) / 16000.0
        total_audio_duration += dur

        input_tensor = audio_arr.reshape(1, -1).astype(np.float32)

        t0 = time.perf_counter()
        outputs = session.run(None, {"input_values": input_tensor})
        t1 = time.perf_counter()

        total_inference_time += (t1 - t0)

        # Output logits shape: [1, seq_len, vocab_size]
        logits = outputs[0][0]
        raw_text = decoder.decode_greedy(logits)

        # Apply official syllabification
        syllabified_text = syllabify(raw_text)

        results.append({
            id_col: sample_id,
            "Target": syllabified_text,
        })

    rtf = total_inference_time / total_audio_duration if total_audio_duration > 0 else 0.0
    logger.info("=" * 60)
    logger.info(f"Total Test Audio: {total_audio_duration:.2f} seconds ({total_audio_duration/60:.2f} min)")
    logger.info(f"Total Inference Time: {total_inference_time:.2f} seconds")
    logger.info(f"Overall Real-Time Factor (RTF): {rtf:.4f} (Limit: <= 1.0)")
    if rtf <= 1.0:
        logger.info("✅ RTF Limit PASSED on single CPU thread!")
    else:
        logger.warning(f"⚠️ RTF Limit EXCEEDED: {rtf:.4f}")
    logger.info("=" * 60)

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Generate submission for Fongbe ASR Challenge")
    parser.add_argument("--model_path", type=str, required=True, help="Path to quantized ONNX model")
    parser.add_argument("--vocab_path", type=str, default="configs/vocab/vocab.json", help="Path to vocab.json")
    parser.add_argument("--test_csv", type=str, default="data/raw/Test.csv", help="Path to Test.csv")
    parser.add_argument("--audio_dir", type=str, default="data/raw/test_audio", help="Directory of test audio")
    parser.add_argument("--output", type=str, default="submissions/submission.csv", help="Output submission CSV")
    parser.add_argument("--id_col", type=str, default="ID", help="Identifier column in CSV")
    parser.add_argument("--path_col", type=str, default="Audio", help="Audio path/filename column in CSV")
    args = parser.parse_args()

    test_csv = Path(args.test_csv)
    if not test_csv.exists():
        logger.error(f"Test CSV not found at {test_csv}. Please run after downloading dataset.")
        sys.exit(1)

    df_test = pd.read_csv(test_csv)
    sub_df = run_inference(
        onnx_model_path=Path(args.model_path),
        vocab_path=Path(args.vocab_path),
        test_df=df_test,
        audio_dir=Path(args.audio_dir),
        id_col=args.id_col,
        path_col=args.path_col,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_path, index=False)
    logger.info(f"✅ Submission saved to {out_path} ({len(sub_df)} rows).")


if __name__ == "__main__":
    main()
