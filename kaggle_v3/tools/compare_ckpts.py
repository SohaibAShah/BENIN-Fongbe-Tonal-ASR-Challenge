"""Compare checkpoints with the (fixed) evaluate(): reliable fast-val (same 200 clips as training)
and held-out photo-description audio (uncertain clips >15 s, never used in training).

Usage: .venv/bin/python kaggle_v3/tools/compare_ckpts.py name=ckpt_dir [name=ckpt_dir ...]
"""
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import train_w2v_bert as T  # noqa: E402
from normalize import tonal_target  # noqa: E402


def prep(csv):
    d = pd.read_csv(ROOT / csv)
    d["target"] = d["transcription"].map(tonal_target).str.strip()
    return d[d["audio_path"].map(lambda p: (ROOT / p).exists()) & (d["target"] != "")]


rel = prep("Train_reliable.csv")
fast = rel[rel.recommended_validation == 1].sample(200, random_state=2026)
unc = prep("Train_uncertain.csv")
unc_ho = unc[(unc.duration > 15) & (unc.duration <= 25)].sample(int(os.environ.get("N_UNC", "150")), random_state=0)
sets = {"reliable_fast200": fast, f"uncertain_heldout{len(unc_ho)}": unc_ho}

ckpts = [a.split("=", 1) for a in sys.argv[1:]] or [
    ["v2", "models/w2v_bert_v2_religious/best_model"],
    ["v3cpu_s1_step302", "kaggle_v3/out_s1/v3/resume_state"],
]
proc = Wav2Vec2BertProcessor.from_pretrained(ROOT / "models/w2v_bert_v2_religious/best_model")
for name, ck in ckpts:
    m = Wav2Vec2BertForCTC.from_pretrained(ROOT / ck).to("cuda").half().eval()
    for sname, df in sets.items():
        ds = T.FongbeSpeechDataset(df, ROOT, proc.feature_extractor, proc.tokenizer, is_train=False)
        dl = DataLoader(ds, batch_size=4, collate_fn=T.CollateFn(proc), num_workers=2)
        r = T.evaluate(m, dl, proc.tokenizer, df, "cuda")
        print(f"{name:18s} {sname:22s} score={r['score']:.4f} TSER={r['TSER']:.4f} "
              f"condTER={r['TER_conditional']:.4f} sylWER={r['syllable_WER']:.4f}", flush=True)
    del m
    torch.cuda.empty_cache()
