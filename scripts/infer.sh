#!/bin/bash
# Example: ./scripts/infer.sh 0,1 e_preds config.size ckpts/BiRefNet-V2
# Multi-GPU inference via torchrun + Accelerator (matches the training launcher).
# inference.py uses Accelerator(even_batches=False), so each rank consumes a strided,
# non-overlapping image subset per testset (no duplicate writes across ranks).

devices=${1:-0}
pred_root=${2:-e_preds}
resolutions=${3:-"config.size"}
ckpt_folder=${4:-$(python3 -c "from glob import glob; import os; print(sorted(glob(os.path.join('ckpts', '*')))[-1])")}

# Count GPUs from comma-separated devices list (e.g. "0,1,2" -> 3, "0" -> 1).
nproc_per_node=$(($(echo ${devices} | grep -o "," | wc -l) + 1))

# resolutions="1024x1024 None"
infer_status=0
for resolution in ${resolutions}; do
    echo "Inferencing in resolution: ${resolution} (DDP across ${nproc_per_node} GPU(s): ${devices})"
    CUDA_VISIBLE_DEVICES=${devices} \
        torchrun --standalone --nproc_per_node ${nproc_per_node} \
        inference.py \
        --pred_root ${pred_root} \
        --resolution ${resolution} \
        --ckpt_folder ${ckpt_folder}
    st=$?
    [ ${st} -ne 0 ] && infer_status=${st}
done

echo Inference finished at $(date)
exit ${infer_status}
