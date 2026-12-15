#!/bin/bash
# Wait for the resume-dataset upload, wait until Kaggle marks it ready, then push the next kernel session.
cd /home/syed/PhD/Zindi_BENIN/kaggle_v3
K="../.venv/bin/python -m kaggle"
while pgrep -f "datasets create -p kaggle_v3/staging/ds_resume|datasets version -p kaggle_v3/staging/ds_resume" >/dev/null; do sleep 30; done
echo "$(date) upload process exited"
for i in $(seq 1 120); do
  s=$($K datasets status sohaibashah/fongbe-v3-resume 2>&1 | tail -1); echo "$(date) status: $s"
  [ "$s" = "ready" ] && break; sleep 30
done
[ "$s" = "ready" ] || { echo "resume dataset not ready; not pushing"; exit 1; }
$K datasets files sohaibashah/fongbe-v3-resume 2>&1 | head -15
$K kernels push -p kernel 2>&1
sleep 90; $K kernels status sohaibashah/fongbe-v3-w2vbert-train 2>&1
echo "$(date) PUSHED"
