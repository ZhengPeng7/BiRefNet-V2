#!/bin/bash
# Run script
# Settings of training & test for different tasks.
method=${1:-"BiRefNetv2"}
task=$(python3 -m configs.config --print_task)
case "${task}" in
    'DIS5K') epochs=50 && save_last=20 && save_step=5 ;;
    'COD') epochs=50 && save_last=20 && save_step=5 ;;
    'HRSOD') epochs=50 && save_last=20 && save_step=5 ;;
    'General') epochs=200 && save_last=50 && save_step=5 ;;
    'General-2K') epochs=250 && save_last=30 && save_step=2 ;;
    'Matting') epochs=150 && save_last=50 && save_step=5 ;;
    'PolypSeg') epochs=50 && save_last=20 && save_step=5 ;;
esac

# Train
devices=${2:-"0"} && devices=${devices%%,} && devices=${devices##,}
nproc_per_node=$(($(echo ${devices} | grep -o "," | wc -l) + 1))

resume_weights_path='path_to_a_pth'

echo Training started at $(date)
echo "${nproc_per_node}-GPU mode received..."
CUDA_VISIBLE_DEVICES=${devices} \
    torchrun --standalone --nproc_per_node ${nproc_per_node} \
    train.py \
    --ckpt_dir ckpts/${method} \
    --epochs ${epochs} \
    --resume ${resume_weights_path}

echo Training finished at $(date)
