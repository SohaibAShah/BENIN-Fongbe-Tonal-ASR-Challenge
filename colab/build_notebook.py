"""Build colab/fongbe_v4_colab.ipynb (v4 full fine-tune on Google Colab).

Run: .venv/bin/python colab/build_notebook.py
"""
import json
import sys
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# Fongbe v4 on Google Colab: full fine-tune of w2v-BERT 2.0 from v2

Same run as the Kaggle kernel `kaggle_v3/kernel_v4/kernel.py`: about 298 h of data (reliable, religious, and filtered/weighted uncertain p1/p2/p3), 6,000 steps at an effective batch of 16, lr 3e-5, then test inference (beam 64, α 0.5, β 1.0, batch 1).

**One-time setup**
1. *Runtime → Change runtime type →* a GPU (A100 or L4 if you have them, T4 otherwise).
2. Add one Colab secret (key icon on the left) with notebook access on: `KAGGLE_API_TOKEN` = a Kaggle API token (starts with `KGAT_`) of the account `sohaibashah`, which owns the private datasets. Put it only in the secret, never in the notebook text.
3. Have about 12 GB free on Google Drive (resume_state 3.5 GB + best_model 2.3 GB, briefly doubled while a new copy replaces the old). The checkpoints for the run live in `MyDrive/fongbe_v4_colab/`.

**Every session:** *Runtime → Run all.* The notebook resumes on its own from `MyDrive/fongbe_v4_colab/resume_state` if it exists. Check-ins: `MyDrive/fongbe_v4_colab/train.log` and `status.json`.
""")

code(r'''
# 1. Config
import os, sys, time, json, glob, shutil, subprocess, threading
from pathlib import Path

T_START = time.time()
MAX_STEPS = 6000
SESSION_MIN = 11.5 * 60      # stop training this long after the notebook starts (free tier: lower it to ~ 4*60)
RESERVE_MIN = 75             # kept for the last save, Drive sync and (at the end) test inference
SAVE_EVERY = 250             # local resume_state every N steps; each new one is mirrored to Drive
EVAL_EVERY = 500
PURGE_DRIVE_TRASH = True     # permanently delete replaced checkpoints (only items inside RUN) so they don't fill Drive quota

RUN = Path("/content/drive/MyDrive/fongbe_v4_colab")   # persistent: resume_state, best_model, logs, submissions
LOCAL = Path("/content/v4")                            # trainer output_dir (fast local disk)
KDL = Path("/content/kaggle")                          # Kaggle downloads
DATA = Path("/content/fongbe")                         # --root: DATA/audio/<split>/*.flac
CODE = Path("/content/code")
for p in (LOCAL, KDL, DATA):
    p.mkdir(parents=True, exist_ok=True)

import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> GPU"
gpu = torch.cuda.get_device_properties(0)
GPU_GB = gpu.total_memory / 2**30
MICRO, ACCUM = (8, 2) if GPU_GB >= 38 else (4, 4)      # effective batch 16 either way
print(f"GPU {gpu.name} {GPU_GB:.0f} GB -> micro {MICRO} x accum {ACCUM}")
print("local disk free: %.0f GB" % (shutil.disk_usage("/content").free / 2**30))
''')

code(r'''
# 2. Google Drive (persistent run folder)
from google.colab import drive
drive.mount("/content/drive")
RUN.mkdir(parents=True, exist_ok=True)
print("Drive free: %.1f GB" % (shutil.disk_usage("/content/drive/MyDrive").free / 2**30))
print("existing run files:", sorted(os.listdir(RUN)))

drive_svc, RUN_ID = None, None
if PURGE_DRIVE_TRASH:
    try:
        from google.colab import auth
        auth.authenticate_user()
        from googleapiclient.discovery import build
        drive_svc = build("drive", "v3", cache_discovery=False)
    except Exception as e:
        print("Drive API unavailable, replaced checkpoints will sit in Drive trash:", repr(e))
''')

code(r'''
# 3. Dependencies + Kaggle credentials (from Colab secrets; never printed)
def sh(cmd, check=True, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check, **kw)

sh(f"{sys.executable} -m pip install -q -U kaggle transformers==5.23.0 bitsandbytes rapidfuzz==3.14.6 pyctcdecode soundfile")
LM_OK = sh(f"{sys.executable} -m pip install -q kenlm", check=False).returncode == 0
print("kenlm:", LM_OK)

from google.colab import userdata
def secret(name):
    try:
        return (userdata.get(name) or "").strip().strip("'\"")
    except Exception:   # secret missing or notebook access off
        return ""

token = secret("KAGGLE_API_TOKEN") or secret("KAGGLE_KEY")
assert token, "Add the Colab secret KAGGLE_API_TOKEN and switch its notebook access on"
if token.startswith("KGAT_"):
    os.environ["KAGGLE_API_TOKEN"] = token
else:                   # legacy 32-character key from kaggle.json
    os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = secret("KAGGLE_USERNAME"), token
sh([sys.executable, "-m", "kaggle", "datasets", "files", "sohaibashah/fongbe-v3-code"])   # fail early on bad credentials
sh("nvidia-smi", check=False)
''')

code(r'''
# 4. Data from the private Kaggle datasets (skipped if this VM already has them)
DATASETS = ["sohaibashah/fongbe-v3-code", "sohaibashah/fongbe-w2vbert-v2-ckpt",
            "sohaibashah/fongbe-v4-audio-extra", "sohaibashah/fongbe-v3-audio"]
for ds in DATASETS:
    dst = KDL / ds.split("/")[1]
    if (dst / ".done").exists():
        print("have", ds); continue
    shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
    t = time.time()
    sh([sys.executable, "-m", "kaggle", "datasets", "download", "-d", ds, "-p", str(dst), "--unzip", "-q"])
    for z in glob.glob(str(dst / "*.zip")):   # older CLIs leave the zip
        sh(["unzip", "-q", "-o", z, "-d", str(dst)]); os.remove(z)
    for tr in glob.glob(str(dst / "**/*.tar"), recursive=True):  # in case archives came back unextracted
        sh(["tar", "-xf", tr, "-C", str(Path(tr).parent)]); os.remove(tr)
    (dst / ".done").touch()
    print(f"{ds}: {(time.time() - t) / 60:.1f} min, disk free {shutil.disk_usage('/content').free / 2**30:.0f} GB")

# code + CSVs
code_src = Path(glob.glob(str(KDL / "fongbe-v3-code/**/scripts/train_w2v_bert.py"), recursive=True)[0]).parent.parent
shutil.rmtree(CODE, ignore_errors=True); shutil.copytree(code_src, CODE)
CKPT = Path(glob.glob(str(KDL / "fongbe-w2vbert-v2-ckpt/**/model.safetensors"), recursive=True)[0]).parent

# merge every audio source of each split into DATA/audio/<split> (symlinks; train_uncertain comes from two datasets)
for split in ["train_reliable", "train_religious", "train_uncertain", "test"]:
    out = DATA / "audio" / split
    out.mkdir(parents=True, exist_ok=True)
    srcs = [d for d in glob.glob(str(KDL / f"**/audio/{split}"), recursive=True) if os.path.isdir(d)]
    for s in srcs:
        for f in os.listdir(s):
            link = out / f
            if not link.exists():
                os.symlink(os.path.join(s, f), link)
    print(f"{split}: {len(os.listdir(out)):,} files from {len(srcs)} source(s)")
# expected: reliable ~47.9k+, religious ~16.3k+, uncertain 64,727, test 9,407
''')

code(r'''
# 5. Drive mirror: copy each new local resume_state / best_model to RUN atomically
#    (RUN/<name>.tmp -> swap), plus logs. Replaced copies are purged from Drive trash.
def _run_folder_id():
    global RUN_ID
    if RUN_ID is None and drive_svc is not None:
        r = drive_svc.files().list(q=f"name='{RUN.name}' and 'root' in parents and trashed=false and "
                                     "mimeType='application/vnd.google-apps.folder'", fields="files(id)").execute()
        RUN_ID = r["files"][0]["id"] if r.get("files") else None
    return RUN_ID

def purge_trash():
    """Permanently delete trashed items whose parent is the run folder (old checkpoints only)."""
    try:
        fid = _run_folder_id()
        if fid is None:
            return
        r = drive_svc.files().list(q=f"'{fid}' in parents and trashed=true", fields="files(id,name)").execute()
        for f in r.get("files", []):
            drive_svc.files().delete(fileId=f["id"]).execute()
            print("purged from Drive trash:", f["name"], flush=True)
    except Exception as e:
        print("purge skipped:", repr(e), flush=True)

def drive_put_dir(src: Path, name: str, must_have: str):
    snap = LOCAL.parent / "snap" / name       # local snapshot first, so a trainer save mid-copy can't mix versions
    shutil.rmtree(snap, ignore_errors=True)
    shutil.copytree(src, snap)
    if not (snap / must_have).exists():
        raise RuntimeError(f"incomplete snapshot of {src}")
    tmp, dst, old = RUN / f"{name}.tmp", RUN / name, RUN / f"{name}.old"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(snap, tmp)
    shutil.rmtree(old, ignore_errors=True)
    if dst.exists():
        dst.rename(old)
    tmp.rename(dst)
    shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(snap, ignore_errors=True)

_synced = {}
def sync_once(verbose=False):
    for name, must in (("resume_state", "trainer_state.pt"), ("best_model", "model.safetensors")):
        f = LOCAL / name / must
        try:
            m = f.stat().st_mtime
        except FileNotFoundError:
            continue
        if _synced.get(name) == m:
            continue
        t = time.time()
        try:
            drive_put_dir(LOCAL / name, name, must)
            _synced[name] = m
            print(f"[sync] {name} -> Drive in {time.time() - t:.0f}s", flush=True)
        except Exception as e:
            print(f"[sync] {name} failed (retry next round): {e!r}", flush=True)
    for fn in ("status.json", "train.log"):
        if (LOCAL / fn).exists():
            shutil.copy2(LOCAL / fn, RUN / fn)
    if drive_svc is not None:
        purge_trash()

_stop = threading.Event()
def _sync_loop():
    while not _stop.wait(60):
        sync_once()
''')

code(r'''
# 6. Train (resumes from Drive if RUN/resume_state exists)
for name in ("resume_state", "best_model"):  # finish a swap that a disconnect interrupted
    if not (RUN / name).exists() and (RUN / f"{name}.old").exists():
        (RUN / f"{name}.old").rename(RUN / name)
resume = (RUN / "resume_state" / "trainer_state.pt").exists()
if (RUN / "best_model" / "model.safetensors").exists():
    # the trainer copies RUN/best_model to LOCAL with mtimes kept: don't upload it straight back
    _synced["best_model"] = (RUN / "best_model" / "model.safetensors").stat().st_mtime
budget = SESSION_MIN - (time.time() - T_START) / 60 - RESERVE_MIN
print(f"resume={resume}  training budget {budget:.0f} min")

args = [sys.executable, "-u", str(CODE / "scripts" / "train_w2v_bert.py"),
        "--train_csv", str(CODE / "Train_reliable.csv"),
        "--religious_csv", str(CODE / "Train_religious.csv"),
        "--uncertain_csv", str(CODE / "Train_uncertain_filtered.csv"),
        "--unc_val_csv", str(CODE / "Train_uncertain.csv"), "--n_unc_val", "150",
        "--root", str(DATA), "--audio_ext", ".flac",
        "--init_from", str(CKPT), "--output_dir", str(LOCAL),
        "--max_steps", str(MAX_STEPS), "--batch_size", str(MICRO), "--grad_accum", str(ACCUM),
        "--lr", "3e-5", "--warmup_steps", "300", "--eval_steps", str(EVAL_EVERY), "--n_val_fast", "300",
        "--mask_time_prob", "0.05", "--num_workers", "2",
        "--save_every", str(SAVE_EVERY), "--time_budget_min", f"{budget:.0f}"]
if resume:
    args += ["--resume_dir", str(RUN)]

if (RUN / "train.log").exists() and not (LOCAL / "train.log").exists():
    shutil.copy2(RUN / "train.log", LOCAL / "train.log")   # keep one log across sessions
_stop.clear()
syncer = threading.Thread(target=_sync_loop, daemon=True); syncer.start()
with open(LOCAL / "train.log", "a") as log:
    log.write(f"\n===== Colab session {time.strftime('%Y-%m-%d %H:%M')} {gpu.name} micro={MICRO} accum={ACCUM} resume={resume} =====\n")
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=CODE)
    for line in proc.stdout:
        if "Warning" in line or "warnings.warn" in line:
            continue
        print(line, end="", flush=True)
        log.write(line); log.flush()
    rc = proc.wait()
_stop.set(); syncer.join()
sync_once()   # final mirror of resume_state / best_model / logs
print("training exit code", rc)
status = json.loads((LOCAL / "status.json").read_text()) if (LOCAL / "status.json").exists() else {"done": False}
print("status:", status)
''')

code(r'''
# 7. Test inference once training is done (batch 1: infer.py would decode padded frames otherwise)
if status.get("done") and (LOCAL / "best_model").exists():
    import csv   # not pandas: pip changed numpy under this kernel, so importing pandas here can fail
    with open(CODE / "Test.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["audio_path"] = r["audio_path"].replace(".wav", ".flac")
    with open("/content/Test_flac.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "test clips")
    base = [sys.executable, "-u", str(CODE / "scripts" / "infer.py"), "--csv", "/content/Test_flac.csv", "--root", str(DATA),
            "--model_dir", str(LOCAL / "best_model"), "--device", "cuda", "--batch_size", "1"]
    (RUN / "submissions").mkdir(exist_ok=True)
    sh(base + ["--output", str(RUN / "submissions" / "sub_w2v_bert_v4_greedy.csv")], check=False, cwd=CODE)
    if LM_OK:
        sh(base + ["--output", str(RUN / "submissions" / "sub_w2v_bert_v4_lm_beam64.csv"),
                   "--lm", str(CODE / "models/lm/fongbe_3gram.arpa"),
                   "--alpha", "0.5", "--beta", "1.0", "--beam_width", "64"], check=False, cwd=CODE)
    print(sorted(os.listdir(RUN / "submissions")))
else:
    print(f"Not done yet (step {status.get('step')}/{MAX_STEPS}). Start a new session and Run all to continue.")
print(f"session finished in {(time.time() - T_START) / 60:.0f} min")
''')

code(r'''
# 8. (optional) Progress at a glance
!grep -E "Validation|Uncertain-val|Combined|New Best|Resumed|Time budget" {RUN}/train.log | tail -20
!tail -3 {RUN}/train.log
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_name("fongbe_v4_colab.ipynb")

if "v5" in sys.argv[1:]:   # v5 = continue from v4's best model: same data, fresh schedule, lower peak lr
    def sub(old, new):
        hits = 0
        for c in cells:
            text = "".join(c["source"])
            hits += text.count(old)
            c["source"] = text.replace(old, new).splitlines(keepends=True)
        assert hits, f"v5 edit found nothing: {old!r}"
    sub("# Fongbe v4 on Google Colab: full fine-tune of w2v-BERT 2.0 from v2",
        "# Fongbe v5 on Google Colab: continue training from the v4 best model")
    sub("Same run as the Kaggle kernel `kaggle_v3/kernel_v4/kernel.py`: about", "Warm start from `MyDrive/fongbe_v4_colab/best_model` on about")
    sub("lr 3e-5, then", "lr 2e-5, then")
    sub('"--lr", "3e-5"', '"--lr", "2e-5"')
    sub('RUN = Path("/content/drive/MyDrive/fongbe_v4_colab")', 'RUN = Path("/content/drive/MyDrive/fongbe_v5_colab")')
    sub("MyDrive/fongbe_v4_colab/resume_state", "MyDrive/fongbe_v5_colab/resume_state")
    sub("The checkpoints for the run live in `MyDrive/fongbe_v4_colab/`", "The checkpoints for this run live in `MyDrive/fongbe_v5_colab/`")
    sub("MyDrive/fongbe_v4_colab/train.log", "MyDrive/fongbe_v5_colab/train.log")
    sub('LOCAL = Path("/content/v4")', 'LOCAL = Path("/content/v5")')
    sub('"sohaibashah/fongbe-w2vbert-v2-ckpt",\n', '\n')
    sub('CKPT = Path(glob.glob(str(KDL / "fongbe-w2vbert-v2-ckpt/**/model.safetensors"), recursive=True)[0]).parent',
        'CKPT = Path("/content/drive/MyDrive/fongbe_v4_colab/best_model")   # v4 step 6000\n'
        'assert (CKPT / "model.safetensors").exists() and (CKPT / "vocab.json").exists(), f"v4 model missing: {CKPT}"')
    sub("pip install -q kenlm", "pip install -q https://github.com/kpu/kenlm/archive/master.zip")
    sub("sub_w2v_bert_v4_", "sub_w2v_bert_v5_")
    out = Path(__file__).with_name("fongbe_v5_colab.ipynb")

if "v5b" in sys.argv[1:]:   # v5b = v5 plus the upgraded recipe (needs "v5 v5b"); separate run folder
    assert "v5" in sys.argv[1:], "run: build_notebook.py v5 v5b"
    sub("# Fongbe v5 on Google Colab: continue training from the v4 best model",
        "# Fongbe v5b on Google Colab: continue from v4 with regularisation, InterCTC and religious upsampling")
    sub("6,000 steps at an effective batch of 16, lr 2e-5, then",
        "12,000 steps at an effective batch of 32, lr 2.5e-5, dropout, SpecAugment, audio gain/noise, InterCTC, "
        "religious clips weighted 1.8, then")
    sub("fongbe_v5_colab", "fongbe_v5b_colab")
    sub('LOCAL = Path("/content/v5")', 'LOCAL = Path("/content/v5b")')
    sub("MAX_STEPS = 6000", "MAX_STEPS = 12000")
    sub("EVAL_EVERY = 500", "EVAL_EVERY = 1000")
    sub("(8, 2) if GPU_GB >= 38 else (4, 4)      # effective batch 16 either way",
        "(8, 4) if GPU_GB >= 38 else (4, 8)      # effective batch 32 either way")
    sub('"--lr", "2e-5", "--warmup_steps", "300"', '"--lr", "2.5e-5", "--warmup_steps", "600"')
    sub('"--mask_time_prob", "0.05", "--num_workers", "2",',
        '"--mask_time_prob", "0.075", "--mask_feature_prob", "0.05", "--num_workers", "2",\n'
        '        "--dropout", "0.1", "--layerdrop", "0.05", "--augment", "--religious_weight", "1.8", "--inter_ctc_weight", "0.3",')
    sub("sub_w2v_bert_v5_", "sub_w2v_bert_v5b_")
    sub('# 6. Train (resumes from Drive if RUN/resume_state exists)',
        '# 6. Train (resumes from Drive if RUN/resume_state exists)\n'
        'assert "--inter_ctc_weight" in (CODE / "scripts" / "train_w2v_bert.py").read_text(), '
        '"old trainer downloaded: delete /content/kaggle/fongbe-v3-code and rerun cell 4"')
    sub("Validation|Uncertain-val|", "-val|")
    out = Path(__file__).with_name("fongbe_v5b_colab.ipynb")

if "cli" in sys.argv[1:]:   # run with `colab exec`: no browser, so no Colab secrets and no Drive API login
    assert "v5b" in sys.argv[1:], "run: build_notebook.py v5 v5b cli"
    sub("PURGE_DRIVE_TRASH = True", "PURGE_DRIVE_TRASH = False")
    sub('drive.mount("/content/drive")', 'if not os.path.isdir("/content/drive/MyDrive"):   # `colab drivemount` does this\n'
        '    drive.mount("/content/drive")')
    sub('token = secret("KAGGLE_API_TOKEN") or secret("KAGGLE_KEY")', 'token = Path("/content/kaggle_token").read_text().strip()')
    sub('assert token, "Add the Colab secret KAGGLE_API_TOKEN and switch its notebook access on"',
        'assert token, "upload the Kaggle token to /content/kaggle_token"')
    # without the Drive API, deleted checkpoints sit in the trash and still use quota: empty them first
    sub("def drive_put_dir(src: Path, name: str, must_have: str):",
        "def drop_dir(p: Path):\n"
        "    for f in p.rglob(\"*\"):\n"
        "        if f.is_file():\n"
        "            os.truncate(f, 0)\n"
        "    shutil.rmtree(p, ignore_errors=True)\n\n"
        "def drive_put_dir(src: Path, name: str, must_have: str):")
    sub("    shutil.rmtree(tmp, ignore_errors=True)\n    shutil.copytree(snap, tmp)\n    shutil.rmtree(old, ignore_errors=True)\n",
        "    drop_dir(tmp)\n    shutil.copytree(snap, tmp)\n    drop_dir(old)\n")
    sub("    tmp.rename(dst)\n    shutil.rmtree(old, ignore_errors=True)\n", "    tmp.rename(dst)\n    drop_dir(old)\n")
    out = Path(__file__).with_name("fongbe_v5b_cli.ipynb")

out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
