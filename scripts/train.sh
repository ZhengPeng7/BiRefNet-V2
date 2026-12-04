#!/bin/bash
# Example: ./scripts/train.sh BiRefNet-V2 0,1
# Run script
# Settings of training & test for different tasks.
method=${1:-"BiRefNet-V2"}
task=$(python3 -m configs.config --print_task)
case "${task}" in
    'DIS5K') epochs=50 && save_last=20 && save_step=2 ;;
    'COD') epochs=30 && save_last=20 && save_step=2 ;;
    'HRSOD') epochs=20 && save_last=10 && save_step=2 ;;
    'General') epochs=200 && save_last=50 && save_step=5 ;;
    'General-2K') epochs=250 && save_last=50 && save_step=5 ;;
    'Matting') epochs=50 && save_last=20 && save_step=10 ;;
    'PolypSeg') epochs=50 && save_last=20 && save_step=10 ;;
esac

# Train
devices=${2:-"0"} && devices=${devices%%,} && devices=${devices##,}
nproc_per_node=$(($(echo ${devices} | grep -o "," | wc -l) + 1))

finetune_weights='path_to_a_pth'

echo Training started at $(date)
echo "${nproc_per_node}-GPU mode received..."
CUDA_VISIBLE_DEVICES=${devices} \
    torchrun --standalone --nproc_per_node ${nproc_per_node} \
    train.py \
    --ckpt_dir ckpts/${method} \
    --epochs ${epochs} \
    --finetune ${finetune_weights}
train_status=$?

echo Training finished at $(date)
exit ${train_status}
