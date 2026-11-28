"""Kaggle runner (CPU or GPU) for Fongbe v3 multi-domain training (w2v-BERT 2.0) + test inference.

CPU mode (no GPU): bottom 20 of 24 encoder layers frozen, top 4 + CTC head trained, 800 steps,
chained across 12 h sessions via resume_state/.

Inputs (private datasets):
  fongbe-v3-code     scripts, CSVs, normalize/score/syllabify, 3-gram ARPA
  fongbe-v3-audio    train_reliable/religious/uncertain/test FLAC tarballs
  fongbe-w2vbert-v2-ckpt   v2 warm-start checkpoint
  fongbe-v3-resume   (optional) resume_state/ + best_model/ from a previous session

Outputs (/kaggle/working/v3):
  best_model/, resume_state/ (if stopped by time budget), final_model/ (if done),
  status.json, train.log, submission CSVs (if done).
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
RESERVE_MIN = 40  # setup already spent is measured; this reserves time for saving + test inference
WORK = Path("/kaggle/working/v3")
DATA = Path("/kaggle/temp/fongbe")
WORK.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=kw.pop("check", True), **kw)


def find_input(marker):
    hits = sorted(glob.glob(f"/kaggle/input/**/{marker}", recursive=True))
    return Path(hits[0]).parent if hits else None


# 1. Dependencies
sh(f"{sys.executable} -m pip install -q transformers==5.23.0 rapidfuzz==3.14.6 pyctcdecode", check=False)
lm_ok = sh(f"{sys.executable} -m pip install -q kenlm", check=False).returncode == 0
sh("nvidia-smi || lscpu | head -20; free -g; df -h /kaggle/temp /kaggle/working", check=False)

# 2. Locate inputs
code_src = find_input("train_w2v_bert.py").parent  # scripts/ -> dataset root
ckpt_dir = find_input("model.safetensors")
resume_dir = None
for p in glob.glob("/kaggle/input/**/resume_state/trainer_state.pt", recursive=True):
    resume_dir = Path(p).parent.parent
for p in sorted(glob.glob("/kaggle/input/**/model.safetensors", recursive=True)):
    if "resume_state" not in p and "best_model" not in p:
        ckpt_dir = Path(p).parent
print("code:", code_src, "| ckpt:", ckpt_dir, "| resume:", resume_dir, flush=True)

CODE = Path("/kaggle/temp/code")
if CODE.exists():
    shutil.rmtree(CODE)
shutil.copytree(code_src, CODE)

# 3. Audio: use pre-extracted dirs if Kaggle unpacked the tars, else extract.
for split in ["train_reliable", "train_religious", "train_uncertain", "test"]:
    dst = DATA / "audio" / split
    if dst.exists():
        continue
    extracted = glob.glob(f"/kaggle/input/**/audio/{split}", recursive=True)
    if extracted and Path(extracted[0]).is_dir():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(extracted[0], dst)
        continue
    tars = glob.glob(f"/kaggle/input/**/{split}.tar", recursive=True)
    assert tars, f"no audio for {split}"
    t = time.time()
    with tarfile.open(tars[0]) as tf:
        tf.extractall(DATA)
    print(f"extracted {split} in {time.time() - t:.0f}s", flush=True)
for split in ["train_reliable", "train_religious", "train_uncertain", "test"]:
    print(split, len(os.listdir(DATA / "audio" / split)), "files", flush=True)

# 4. Training
import torch  # noqa: E402

n_gpu = torch.cuda.device_count()
on_cpu = n_gpu == 0
micro, accum = (4, 2) if n_gpu >= 2 else (4, 4)  # effective batch 16 either way
elapsed_min = (time.time() - T_START) / 60
budget = SESSION_LIMIT_MIN - elapsed_min - RESERVE_MIN
print(f"GPUs={n_gpu} cpu={on_cpu} cores={os.cpu_count()} micro={micro} accum={accum} training budget={budget:.0f} min", flush=True)

train_args = [
    str(CODE / "scripts" / "train_w2v_bert.py"),
    "--train_csv", str(CODE / "Train_reliable.csv"),
    "--religious_csv", str(CODE / "Train_religious.csv"),
    "--uncertain_csv", str(CODE / "Train_uncertain.csv"),
    "--root", str(DATA),
    "--audio_ext", ".flac",
    "--init_from", str(ckpt_dir),
    "--output_dir", str(WORK),
    "--max_steps", "800" if on_cpu else "3000",
    "--batch_size", str(micro),
    "--grad_accum", str(accum),
    "--lr", "5e-5" if on_cpu else "2.5e-5",
    "--warmup_steps", "50" if on_cpu else "150",
    "--eval_steps", "200",
    "--n_val_fast", "200" if on_cpu else "300",
    "--mask_time_prob", "0.05",
    "--num_workers", "1" if on_cpu else "2",
    "--save_every", "100" if on_cpu else "400",
    "--time_budget_min", f"{budget:.0f}",
]
if on_cpu:
    train_args += ["--freeze_layers", "20", "--no_grad_ckpt", "--skip_final_eval"]
if resume_dir:
    train_args += ["--resume_dir", str(resume_dir)]
launcher = ["torchrun", "--standalone", f"--nproc_per_node={n_gpu}"] if n_gpu > 1 else [sys.executable, "-u"]
with open(WORK / "train.log", "a") as log:
    proc = subprocess.Popen(launcher + train_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=CODE)
    for line in proc.stdout:
        if "Warning" in line or "warnings.warn" in line:
            continue
        print(line, end="", flush=True)
        log.write(line)
    rc = proc.wait()
print("training exit code", rc, flush=True)

status = json.loads((WORK / "status.json").read_text()) if (WORK / "status.json").exists() else {"done": False}
print("status:", status, flush=True)

# 5. Test inference once training is complete (tone-marked + syllabified by infer.py)
if status.get("done") and (WORK / "best_model").exists() and not on_cpu:
    import pandas as pd

    test = pd.read_csv(CODE / "Test.csv")
    test["audio_path"] = test["audio_path"].str.replace(".wav", ".flac", regex=False)
    test_csv = Path("/kaggle/temp/Test_flac.csv")
    test.to_csv(test_csv, index=False)
    base = [sys.executable, "-u", str(CODE / "scripts" / "infer.py"), "--csv", str(test_csv), "--root", str(DATA),
            "--model_dir", str(WORK / "best_model"), "--device", "cuda", "--batch_size", "8"]
    sh(base + ["--output", str(WORK / "sub_w2v_bert_v3_greedy.csv")], check=False, cwd=CODE)
    if lm_ok:
        sh(base + ["--output", str(WORK / "sub_w2v_bert_v3_lm.csv"), "--lm", str(CODE / "models/lm/fongbe_3gram.arpa"),
                   "--alpha", "0.3", "--beta", "0.5"], check=False, cwd=CODE)
    # resume_state is not needed once done; keep output small
    shutil.rmtree(WORK / "resume_state", ignore_errors=True)

print(f"kernel finished in {(time.time() - T_START) / 60:.0f} min", flush=True)
