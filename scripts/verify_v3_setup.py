#!/usr/bin/env python3
import sys
from pathlib import Path
import pandas as pd

ROOT = Path("/home/syed/PhD/Zindi_BENIN")
sys.path.insert(0, str(ROOT))
from normalize import tonal_target

def check_setup():
    print("=== Verifying v3 Setup ===")
    
    # 1. Reliable
    df_rel = pd.read_csv(ROOT / "Train_reliable.csv")
    print(f"Reliable rows: {len(df_rel):,}")
    
    # 2. Religious
    df_relig = pd.read_csv(ROOT / "Train_religious.csv")
    print(f"Religious rows: {len(df_relig):,}")
    
    # 3. Uncertain
    df_unc = pd.read_csv(ROOT / "Train_uncertain.csv")
    print(f"Uncertain rows: {len(df_unc):,}")
    print(f"Uncertain null transcriptions: {df_unc['transcription'].isna().sum()}")
    
    # Check how many valid samples after filtering
    df_unc_clean = df_unc.dropna(subset=["transcription"]).copy()
    df_unc_clean["target"] = df_unc_clean["transcription"].map(tonal_target).str.strip()
    df_unc_clean["wav_exists"] = df_unc_clean["audio_path"].map(lambda p: (ROOT / p).exists())
    valid_unc = df_unc_clean[df_unc_clean["wav_exists"] & (df_unc_clean["target"] != "") & (df_unc_clean["duration"] <= 15.0)]
    print(f"Valid Uncertain training samples on disk: {len(valid_unc):,} ({valid_unc['duration'].sum()/3600:.1f} hours)")
    
    # Check audio existence sample in uncertain
    unc_audio_exists = sum((ROOT / p).exists() for p in df_unc["audio_path"].iloc[:1000])
    print(f"Uncertain audio existence (sample 1,000): {unc_audio_exists}/1000")
    
    # Check total audio available in train_uncertain dir
    audio_unc_dir = ROOT / "audio" / "train_uncertain"
    total_wavs = len(list(audio_unc_dir.glob("*.wav")))
    print(f"Total audio files in audio/train_uncertain: {total_wavs:,}")
    
    # 4. Check initial checkpoint
    ckpt_dir = ROOT / "models" / "w2v_bert_v2_religious" / "best_model"
    print(f"Initial checkpoint exists: {ckpt_dir.exists()} ({ckpt_dir})")
    
    # 5. Check tokenizer and vocab
    vocab_path = ckpt_dir / "vocab.json"
    print(f"Vocab exists: {vocab_path.exists()}")
    
    print("=== Setup verification complete ===")

if __name__ == "__main__":
    check_setup()
