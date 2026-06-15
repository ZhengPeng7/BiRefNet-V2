#!/bin/bash
# Example: ./scripts/test.sh 0,1 e_preds config.size ckpts/BiRefNet2
# Thin wrapper kept for backward compatibility: infer (multi-GPU sharded) + eval (CPU).
# train_test.sh bypasses this and calls infer.sh / eval.sh directly to background eval.

devices=${1:-0}
pred_root=${2:-e_preds}
resolutions=${3:-"config.size"}
ckpt_folder=${4:-$(python3 -c "from glob import glob; import os; print(sorted(glob(os.path.join('ckpts', '*')))[-1])")}

bash scripts/infer.sh "${devices}" "${pred_root}" "${resolutions}" "${ckpt_folder}"
st=$?
if [ ${st} -ne 0 ]; then
    echo "[test.sh] inference failed (exit ${st}); skipping eval to avoid scoring stale/partial predictions." >&2
    exit ${st}
fi
bash scripts/eval.sh "${pred_root}" "${ckpt_folder}"
