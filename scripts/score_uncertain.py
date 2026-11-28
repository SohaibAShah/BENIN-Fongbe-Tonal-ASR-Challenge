#!/usr/bin/env python3
"""Per-clip agreement between each transcript and what the v2 model hears (automatic filtering of
the uncertain data; manual correction is forbidden by the rules, automatic filtering/weighting is allowed).

v2 was trained on reliable + religious only, so it has never seen the uncertain clips.
For every clip: greedy CTC decode, then score.py's per-pair metrics on plain tone-marked text:
  seg_ser = syllable error ignoring tones   -> does the transcript match the audio at all?
  tser    = syllable error with tones
  cond_ter= tone error on syllables that match without tones -> how much the tones disagree

Also scores the reliable held-out speakers, whose transcripts are clean, as a calibration reference.

    .venv/bin/python scripts/score_uncertain.py            # resumable; writes models/data_filter/clip_scores.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from normalize import tonal_target  # noqa: E402
from score import measure  # noqa: E402
from train_w2v_bert import load_audio  # noqa: E402

OUT = ROOT / "models" / "data_filter" / "clip_scores.csv"
MAX_SEC = 15.0
FRAMES_BUDGET = 16 * 15 * 50  # batch by total audio frames (~16 clips of 15 s)


def candidates():
    u = pd.read_csv(ROOT / "Train_uncertain.csv")
    u["set"] = "uncertain_" + u["protocol"]
    r = pd.read_csv(ROOT / "Train_reliable.csv")
    r = r[r.recommended_validation == 1].copy()
    r["set"] = "reliable_val"
    d = pd.concat([u, r], ignore_index=True)
    d["target"] = d["transcription"].map(tonal_target).str.strip()
    d = d[(d.duration <= MAX_SEC) & (d.target != "") & d.audio_path.map(lambda p: (ROOT / p).exists())]
    return d[["id", "audio_path", "transcription", "duration", "set"]]


def main():
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

    ck = ROOT / "models/w2v_bert_v2_religious/best_model"
    proc = Wav2Vec2BertProcessor.from_pretrained(ck)
    tok = proc.tokenizer
    id2 = {v: k for k, v in tok.get_vocab().items()}
    model = Wav2Vec2BertForCTC.from_pretrained(ck).to("cuda").half().eval()

    d = candidates()
    done = set(pd.read_csv(OUT).id) if OUT.exists() else set()
    d = d[~d.id.isin(done)].sort_values("duration")
    print(f"to score: {len(d)} clips ({d.duration.sum() / 3600:.1f} h); already done: {len(done)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def decode(ids):
        out, prev = [], None
        for i in ids:
            if i != prev and i not in (tok.pad_token_id, tok.unk_token_id):
                out.append(" " if id2[i] == "|" else id2[i])
            prev = i
        return " ".join("".join(out).split())

    rows, batch, n = [], [], 0
    recs = d.to_dict("records")

    def flush(batch):
        audios = [load_audio(ROOT / b["audio_path"]) for b in batch]
        lens = np.array([len(a) for a in audios])
        inp = proc.feature_extractor(audios, sampling_rate=16000, padding=True, return_tensors="pt")
        with torch.no_grad():
            lg = model(input_features=inp.input_features.to("cuda").half(),
                       attention_mask=inp.attention_mask.to("cuda")).logits.float().cpu().numpy()
        T = lg.shape[1]
        for b, a_len, l in zip(batch, lens, lg):
            valid = int(np.ceil(T * a_len / lens.max()))  # drop frames that only cover padding
            hyp = decode(l[:valid].argmax(-1))
            m = measure([(b["transcription"], hyp)])
            rows.append({"id": b["id"], "set": b["set"], "duration": b["duration"], "hyp": hyp,
                         "seg_ser": m["segmental_SER_without_tones"], "tser": m["TSER"],
                         "cond_ter": m["TER_conditional"], "ref_syl": m["counts"]["ref_syllables"]})

    frames = 0
    for rec in recs:
        f = rec["duration"] * 50
        if batch and frames + f > FRAMES_BUDGET:
            flush(batch)
            n += len(batch)
            batch, frames = [], 0
            if len(rows) >= 2000:
                pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                rows = []
                print(f"scored {n + len(done)}", flush=True)
        batch.append(rec)
        frames += f
    if batch:
        flush(batch)
    if rows:
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print("ALL SCORED", flush=True)


if __name__ == "__main__":
    main()
