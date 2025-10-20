#!/bin/bash
# Run script
# Settings of training & test for different tasks.
method=$1
task=$(python3 config.py --print_task)
case "${task}" in
    'DIS5K') epochs=50 && val_last=10 && step=10 ;;
    'COD') epochs=150 && val_last=50 && step=5 ;;
    'HRSOD') epochs=150 && val_last=50 && step=5 ;;
    'General') epochs=200 && val_last=50 && step=5 ;;
    'General-2K') epochs=250 && val_last=30 && step=2 ;;
    'Matting') epochs=150 && val_last=50 && step=5 ;;
esac

# Train
devices=${2:-"0,1,2,3,4,5,6,7"} && devices=${devices%%,} && devices=${devices##,}
nproc_per_node=$(echo ${devices} | grep -o "," | wc -l)
use_multi_gpus=`echo ${nproc_per_node} | awk '{if($e > 0) print "True"; else print "False";}'`

echo Training started at $(date)
resume_weights_path='path_to_a_pth'
if [ ${use_multi_gpus} == "True" ]
then
    # Adapt the nproc_per_node by the number of GPUs. Give 8989 as the default value of master_port.
    echo "Multi-GPU mode received..."
    CUDA_VISIBLE_DEVICES=${devices} \
    torchrun --standalone --nproc_per_node $((nproc_per_node+1)) \
    train.py --ckpt_dir ckpts/${method} --epochs ${epochs} \
        --resume ${resume_weights_path}
else
    echo "Single-GPU mode received..."
    CUDA_VISIBLE_DEVICES=${devices} \
    python train.py --ckpt_dir ckpts/${method} --epochs ${epochs} \
        --resume ${resume_weights_path}
fi

echo Training finished at $(date)
