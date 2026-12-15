#!/usr/bin/env bash
# Start (or resume) the v5b training on Colab with the Colab CLI. Run it in your own terminal:
# the Drive step asks you to approve access. It copies your Kaggle token to the Colab VM.
#   bash colab/start_v5b_cli.sh [L4|T4|A100]
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${1:-L4}
mkdir -p colab/run_v5b
if pgrep -f "colab exec -s v5b " >/dev/null; then echo "v5b is already running"; exit 1; fi
colab sessions | grep -q '\[v5b\]' || colab new -s v5b --gpu "$GPU"
colab upload -s v5b "$HOME/.kaggle/access_token" /content/kaggle_token
colab drivemount -s v5b
# the VM is released only when the notebook reaches its last line, so a dropped connection never kills training
nohup bash -c 'colab exec -s v5b -f colab/fongbe_v5b_cli.ipynb --timeout 0 > colab/run_v5b/exec.log 2>&1
grep -q "session finished in" colab/run_v5b/exec.log && colab stop -s v5b >> colab/run_v5b/exec.log 2>&1' >/dev/null 2>&1 &
echo "started. Follow it with:  tail -f colab/run_v5b/exec.log"
echo "Keep this laptop awake. Check units with:  colab usage"
