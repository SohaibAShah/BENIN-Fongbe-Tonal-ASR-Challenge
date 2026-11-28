import itertools
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyctcdecode
import soundfile as sf
import torch
from transformers import (
    SeamlessM4TFeatureExtractor,
    Wav2Vec2BertForCTC,
    Wav2Vec2BertProcessor,
    Wav2Vec2CTCTokenizer,
)

from normalize import tonal_target
from syllabify import syllabify


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    assert sr == 16000, path
    return audio if audio.ndim == 1 else audio.mean(axis=1)


def main():
    SEED = 2026
    reliable = pd.read_csv("Train_reliable.csv")
    reliable["target"] = reliable.transcription.map(tonal_target).str.strip()
    reliable["wav"] = reliable.audio_path.map(lambda p: str(Path(".") / p))
    available = reliable[reliable.wav.map(lambda p: Path(p).exists()) & (reliable.target != "")]
    valid_df = available[available.recommended_validation == 1].sample(150, random_state=SEED).copy()

    model_dir = Path("models/w2v_bert_v2_religious/best_model")
    vocab_file = model_dir / "vocab.json"
    with open(vocab_file, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    labels = [None] * len(vocab)
    for k, v in vocab.items():
        if k == "[PAD]":
            labels[v] = ""
        elif k == "|":
            labels[v] = " "
        else:
            labels[v] = k

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_file),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        bos_token=None,
        eos_token=None,
    )
    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(str(model_dir))
    processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    model = Wav2Vec2BertForCTC.from_pretrained(str(model_dir)).cuda().eval()

    print("Computing acoustic logits for 150 validation utterances on GPU...")
    logits_list = []
    with torch.no_grad():
        for _, row in valid_df.iterrows():
            audio = load_audio(row.wav)
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**inputs).logits
            logits_list.append(logits[0].cpu().float().numpy())

    valid_df[["id", "transcription"]].to_csv("tune_ref.csv", index=False)

    alphas = [0.1, 0.2, 0.3, 0.4]
    betas = [0.5, 1.0, 1.5, 2.0]

    best_score = float("inf")
    best_params = None

    print(f"\n--- GRID SEARCH: {len(alphas) * len(betas)} COMBINATIONS ---")
    for alpha, beta in itertools.product(alphas, betas):
        decoder = pyctcdecode.build_ctcdecoder(
            labels,
            kenlm_model_path="models/lm/fongbe_3gram.arpa",
            alpha=alpha,
            beta=beta,
        )
        preds = []
        for l in logits_list:
            text = decoder.decode(l, beam_width=10)
            preds.append(syllabify(text))

        sub_df = pd.DataFrame({"id": valid_df["id"].tolist(), "transcription": preds})
        sub_df.to_csv("tune_sub.csv", index=False)

        res = subprocess.run([sys.executable, "score.py", "--reference", "tune_ref.csv", "--submission", "tune_sub.csv"], capture_output=True, text=True)
        # Parse score
        line = res.stdout.strip()
        parts = line.split()
        score = float(parts[1]) if len(parts) > 1 else 999.0
        tser = float(parts[3]) if len(parts) > 3 else 999.0
        print(f"alpha={alpha:.1f}, beta={beta:.1f} -> {line}")
        if score < best_score:
            best_score = score
            best_params = (alpha, beta, tser)

    print(f"\n🏆 BEST HYPERPARAMETERS: alpha={best_params[0]}, beta={best_params[1]} (Score: {best_score:.4f}, TSER: {best_params[2]:.4f})")


if __name__ == "__main__":
    main()
