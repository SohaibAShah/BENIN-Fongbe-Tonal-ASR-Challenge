#!/usr/bin/env bash
# Full test submission from the frugal INT8 system: 48 chunks, 4 single-thread processes at a time.
# Resumable: run it again after an interruption and finished chunks are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=submissions/v4/int8_chunks
OUT=submissions/v4/sub_w2v_bert_v4_int8_lm_beam64.csv
mkdir -p "$WORK"

.venv/bin/python - "$WORK" <<'EOF'
import sys, pandas as pd
t = pd.read_csv("Test.csv")[["id", "audio_path"]]
for i in range(48):
    t.iloc[i::48].to_csv(f"{sys.argv[1]}/in_{i:02d}.csv", index=False)
EOF

run_chunk() {
    i=$1; WORK=submissions/v4/int8_chunks
    [ -f "$WORK/out_$i.csv" ] && return 0
    .venv/bin/python scripts/infer_onnx.py --system models/w2v_bert_v4_onnx2/system --lm models/lm/fongbe_3gram.arpa \
        --alpha 0.5 --beta 1.0 --beam_width 64 --root . --csv "$WORK/in_$i.csv" --output "$WORK/out_$i.part" \
        > "$WORK/log_$i.txt" 2>&1
    mv "$WORK/out_$i.part" "$WORK/out_$i.csv"
    echo "$(date '+%F %T') chunk $i done ($(ls $WORK/out_*.csv | wc -l)/48)"
}
export -f run_chunk
seq -w 0 47 | xargs -P 4 -I{} bash -c 'run_chunk "$1"' _ {}

.venv/bin/python - "$WORK" "$OUT" <<'EOF'
import sys, glob, pandas as pd
parts = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{sys.argv[1]}/out_*.csv"))])
ids = pd.read_csv("Test.csv")["id"]
assert len(parts) == len(ids) and parts.ID.is_unique, (len(parts), len(ids))
parts.set_index("ID").loc[ids].reset_index().to_csv(sys.argv[2], index=False)
print("merged", len(parts), "rows ->", sys.argv[2])
EOF
.venv/bin/python scripts/verify_submission.py "$OUT"
