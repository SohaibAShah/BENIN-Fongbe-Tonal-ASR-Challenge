#!/usr/bin/env python3
"""
Wrapper to launch v3 training on the complete multi-domain corpus:
- Train_reliable.csv (100.6h)
- Train_religious.csv (39.9h)
- Train_uncertain.csv (78.9h valid p1)
Total: 219.4 hours, 92,345 utterances.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/syed/PhD/Zindi_BENIN")
os.chdir(ROOT)

cmd = [
    str(ROOT / ".venv" / "bin" / "python"),
    "-u",
    str(ROOT / "scripts" / "train_w2v_bert.py"),
    "--train_csv", "Train_reliable.csv",
    "--religious_csv", "Train_religious.csv",
    "--uncertain_csv", "Train_uncertain.csv",
    "--root", ".",
    "--init_from", "models/w2v_bert_v2_religious/best_model",
    "--output_dir", "models/w2v_bert_v3_combined",
    "--max_steps", "3000",
    "--batch_size", "2",
    "--grad_accum", "8",
    "--lr", "2.5e-5",
    "--warmup_steps", "150",
    "--eval_steps", "200",
    "--n_val_fast", "300",
    "--mask_time_prob", "0.05",
]

print("Launching v3 Multi-Domain Training:", " ".join(cmd), flush=True)
res = subprocess.run(cmd)
sys.exit(res.returncode)
