"""Kaggle CPU runner for Fongbe v4 (v4-cpu): w2v-BERT 2.0 from v2, bottom 20 of 24 encoder layers frozen
(top 4 + CTC head trained, the v3-cpu recipe), on the v4 data: ~298 h
(reliable + religious + automatically filtered/weighted uncertain p1/p2/p3), then test inference.

Inputs (private datasets):
  fongbe-v3-code           scripts, CSVs (incl. Train_uncertain_filtered.csv), 3-gram ARPA
  fongbe-v3-audio          train_reliable / train_religious / train_uncertain(p1) / test FLAC
  fongbe-v4-audio-extra    train_uncertain unc_031842+ (p2/p3 + extra p1) FLAC
  fongbe-w2vbert-v2-ckpt   v2 warm start
  fongbe-v4-resume         (optional) resume_state/ + best_model/ from a previous session

Outputs (/kaggle/working/v4): best_model/, resume_state/ (if stopped by time budget),
final_model/ (when done), status.json, train.log. No test inference on CPU: run infer.py locally on GPU.
To continue: publish resume_state/ + best_model/ + status.json as sohaibashah/fongbe-v4cpu-resume,
add it to dataset_sources, push again.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

T_START = time.time()
SESSION_LIMIT_MIN = 12 * 60
RESERVE_MIN = 40  # final save + output upload; no test inference on CPU
WORK = Path("/kaggle/working/v4")
DATA = Path("/kaggle/temp/fongbe")
WORK.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=kw.pop("check", True), **kw)


import torch  # noqa: E402

print("CPU cores:", os.cpu_count(), "| GPUs:", torch.cuda.device_count(), flush=True)

# 1. Dependencies
sh(f"{sys.executable} -m pip install -q transformers==5.23.0 rapidfuzz==3.14.6", check=False)
sh("lscpu | head -20; free -g; df -h /kaggle/temp /kaggle/working", check=False)

# 2. Inputs
code_src = Path(glob.glob("/kaggle/input/**/scripts/train_w2v_bert.py", recursive=True)[0]).parent.parent
ckpt_dir = None
for p in sorted(glob.glob("/kaggle/input/**/model.safetensors", recursive=True)):
    if "resume_state" not in p and "best_model" not in p:
        ckpt_dir = Path(p).parent
resume_dir = None
for p in glob.glob("/kaggle/input/**/resume_state/trainer_state.pt", recursive=True):
    resume_dir = Path(p).parent.parent
print("code:", code_src, "| ckpt:", ckpt_dir, "| resume:", resume_dir, flush=True)
CODE = Path("/kaggle/temp/code")
shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(code_src, CODE)

# 3. Audio: merge every source of each split into one real directory of symlinks
#    (train_uncertain comes from two datasets). Tars that Kaggle did not unpack are extracted first.
for t in glob.glob("/kaggle/input/**/*.tar", recursive=True):
    tdir = DATA / "untar" / Path(t).stem
    if not tdir.exists():
        tdir.mkdir(parents=True)
        with tarfile.open(t) as tf:
            tf.extractall(tdir)
        print("extracted", t, flush=True)
for split in ["train_reliable", "train_religious", "train_uncertain", "test"]:
    dst = DATA / "audio" / split
    dst.mkdir(parents=True, exist_ok=True)
    srcs = [d for d in glob.glob(f"/kaggle/input/**/audio/{split}", recursive=True) if os.path.isdir(d)]
    srcs += [d for d in glob.glob(str(DATA / "untar" / "**" / "audio" / split), recursive=True) if os.path.isdir(d)]
    for src in srcs:
        for f in os.listdir(src):
            link = dst / f
            if not link.exists():
                os.symlink(os.path.join(src, f), link)
    print(f"{split}: {len(os.listdir(dst))} files from {len(srcs)} source(s)", flush=True)

# 4. Training on CPU (v3-cpu recipe), chained across sessions via resume_state
budget = SESSION_LIMIT_MIN - (time.time() - T_START) / 60 - RESERVE_MIN
print(f"training budget={budget:.0f} min", flush=True)
train_args = [
    str(CODE / "scripts" / "train_w2v_bert.py"),
    "--train_csv", str(CODE / "Train_reliable.csv"),
    "--religious_csv", str(CODE / "Train_religious.csv"),
    "--uncertain_csv", str(CODE / "Train_uncertain_filtered.csv"),
    "--unc_val_csv", str(CODE / "Train_uncertain.csv"),
    "--n_unc_val", "100",
    "--root", str(DATA),
    "--audio_ext", ".flac",
    "--init_from", str(ckpt_dir),
    "--output_dir", str(WORK),
    "--max_steps", "700",
    "--batch_size", "4",
    "--grad_accum", "4",
    "--lr", "5e-5",
    "--warmup_steps", "50",
    "--eval_steps", "175",
    "--n_val_fast", "200",
    "--mask_time_prob", "0.05",
    "--num_workers", "1",
    "--save_every", "100",
    "--time_budget_min", f"{budget:.0f}",
    "--freeze_layers", "20",
    "--no_grad_ckpt",
    "--skip_final_eval",
]
if resume_dir:
    train_args += ["--resume_dir", str(resume_dir)]
with open(WORK / "train.log", "a") as log:
    proc = subprocess.Popen([sys.executable, "-u"] + train_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=CODE)
    for line in proc.stdout:
        if "Warning" in line or "warnings.warn" in line:
            continue
        print(line, end="", flush=True)
        log.write(line)
    rc = proc.wait()
print("training exit code", rc, flush=True)
status = json.loads((WORK / "status.json").read_text()) if (WORK / "status.json").exists() else {"done": False}
print("status:", status, flush=True)

print(f"kernel finished in {(time.time() - T_START) / 60:.0f} min", flush=True)
