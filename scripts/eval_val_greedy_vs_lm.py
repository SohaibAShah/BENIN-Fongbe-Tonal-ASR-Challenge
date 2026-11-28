import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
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
    valid_df = available[available.recommended_validation == 1].sample(300, random_state=SEED)

    model_dir = Path("models/w2v_bert_baseline/best_model")
    tokenizer = Wav2Vec2CTCTokenizer(
        str(model_dir / "vocab.json"),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        bos_token=None,
        eos_token=None,
    )
    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(str(model_dir))
    processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    model = Wav2Vec2BertForCTC.from_pretrained(str(model_dir)).cuda().eval()

    # 1. Greedy decoding
    preds_greedy = []
    logits_list = []
    print("Running inference on 300 validation samples...")
    with torch.no_grad():
        for _, row in valid_df.iterrows():
            audio = load_audio(row.wav)
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**inputs).logits
            text = processor.batch_decode(logits.argmax(-1).cpu(), skip_special_tokens=True)[0]
            preds_greedy.append(text)
            logits_list.append(logits[0].cpu().float().numpy())

    valid_df = valid_df.copy()
    valid_df["pred_greedy"] = [syllabify(t) for t in preds_greedy]
    valid_df[["id", "transcription"]].to_csv("val_ref.csv", index=False)
    valid_df[["id", "pred_greedy"]].rename(columns={"pred_greedy": "transcription"}).to_csv("val_greedy.csv", index=False)

    print("--- SCORE GREEDY DECODING ---")
    res = subprocess.run([sys.executable, "score.py", "--reference", "val_ref.csv", "--submission", "val_greedy.csv"], capture_output=True, text=True)
    print(res.stdout)

    # 2. LM decoding with pyctcdecode
    try:
        import pyctcdecode
        vocab = tokenizer.get_vocab()
        labels = [None] * len(vocab)
        for k, v in vocab.items():
            if k == "[PAD]":
                labels[v] = ""
            elif k == "|":
                labels[v] = " "
            else:
                labels[v] = k
        decoder = pyctcdecode.build_ctcdecoder(labels, kenlm_model_path="models/lm/fongbe_3gram.arpa", alpha=0.3, beta=1.0)
        preds_lm = []
        for l in logits_list:
            t = decoder.decode(l, beam_width=10)
            preds_lm.append(syllabify(t))
        valid_df["pred_lm"] = preds_lm
        valid_df[["id", "pred_lm"]].rename(columns={"pred_lm": "transcription"}).to_csv("val_lm.csv", index=False)
        print("--- SCORE LM DECODING ---")
        res_lm = subprocess.run([sys.executable, "score.py", "--reference", "val_ref.csv", "--submission", "val_lm.csv"], capture_output=True, text=True)
        print(res_lm.stdout)
    except Exception as e:
        print("LM decoding error:", e)


if __name__ == "__main__":
    main()
