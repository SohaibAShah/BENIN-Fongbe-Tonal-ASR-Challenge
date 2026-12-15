#!/bin/bash
# Wait for audio upload, wait for dataset to be ready, then push the GPU kernel.
cd /home/syed/PhD/Zindi_BENIN/kaggle_v3
K="../.venv/bin/python -m kaggle"
while pgrep -f "kaggle datasets create -p ds_audio" >/dev/null; do sleep 30; done
echo "$(date) upload process exited"
for i in $(seq 1 120); do
  s=$($K datasets status sohaibashah/fongbe-v3-audio 2>&1 | tail -1)
  echo "$(date) status: $s"
  [ "$s" = "ready" ] && break
  sleep 30
done
[ "$s" = "ready" ] || { echo "dataset not ready; not pushing"; exit 1; }
$K kernels push -p kernel 2>&1
sleep 60
$K kernels status sohaibashah/fongbe-v3-w2vbert-train 2>&1
echo "$(date) PUSHED"
