#!/bin/bash
# Example: ./scripts/eval.sh e_preds ckpts/BiRefNet2
# CPU-only evaluation, sequential per-testset. Factored out of test.sh so train_test.sh can background it.

pred_root=${1:-e_preds}
ckpt_folder=${2:-$(python3 -c "from glob import glob; import os; print(sorted(glob(os.path.join('ckpts', '*')))[-1])")}

task=$(python3 -m configs.config --print_task)
testsets=$(python3 -m configs.config --print_testsets)

testsets=(`echo ${testsets} | tr ',' ' '`) && testsets=${testsets[@]}
case "${task}" in
    'DIS5K') metrics='F+WF+MAE+S+E+HCE' ;;
    'COD') metrics='S+F+WF+E+MAE' ;;
    'HRSOD') metrics='S+F+MAE+E' ;;
    'General') metrics='F+MAE+S' ;;
    'General-2K') metrics='F+MAE+S' ;;
    'Matting') metrics='SAD+mMSE+MAD+SAD_T+MSE_T+MAD_T+GRAD+CONN+S+F' ;;
    'PolypSeg') metrics='Dice+IoU+WF+S+E+MAE' ;;
esac

# Serial on purpose: backgrounding per-testset evals gave only ~1.5x (CPU/mem-bandwidth contention)
# and risked OOM-killed partial results. For fan-out, run separate eval.sh on disjoint ckpt_folders.
for testset in ${testsets}; do
    python eval.py --pred_root ${pred_root} --data_lst ${testset} --metrics ${metrics} --ckpt_folder ${ckpt_folder}
done

echo Evaluation finished at $(date)
