devices=${1:-0}
pred_root=${2:-e_preds}
resolutions=${3:-"config.size"}

ckpt_folder=${4:-$(python3 -c "from glob import glob; import os; print(sorted(glob(os.path.join('ckpts', '*')))[-1])")}

# Inference
# resolutions="1024x1024 None"
for resolution in ${resolutions}; do
    echo "Inferencing in resolution: ${resolution}."
    CUDA_VISIBLE_DEVICES=${devices} python inference.py --pred_root ${pred_root} --resolution ${resolution} --ckpt_folder ${ckpt_folder}
done

echo Inference finished at $(date)

# Evaluation (only evaluate predictions from current ckpt_folder)
task=$(python3 -m configs.config --print_task)
testsets=$(python3 -m configs.config --print_testsets)

testsets=(`echo ${testsets} | tr ',' ' '`) && testsets=${testsets[@]}
case "${task}" in
    'DIS5K') metrics='F+MAE+S+HCE' ;;
    'COD') metrics='S+F+WF+E+MAE' ;;
    'HRSOD') metrics='S+F+MAE+E' ;;
    'General') metrics='F+MAE+S' ;;
    'General-2K') metrics='F+MAE+S' ;;
    'Matting') metrics='SAD+mMSE+MAD+SAD_T+MSE_T+MAD_T+GRAD+CONN+S+F' ;;
    'PolypSeg') metrics='Dice+IoU+WF+S+E+MAE' ;;
esac

# NOTE on cross-testset parallelism: backgrounding the per-testset evals with `&` was
# evaluated but the speedup is modest (~1.5x on a 48-core box) because N_testsets *
# num_workers worker processes contend on CPU/memory bandwidth and IPC; worse, in
# resource-constrained or cgroup-limited environments at least one process tends to
# get OOM-killed, leaving partial results. The serial loop below stays correct and
# predictable. If you do want fan-out and your host has the headroom, run multiple
# `bash scripts/test.sh` invocations on disjoint ckpt_folder values instead.
for testset in ${testsets}; do
    python eval.py --pred_root ${pred_root} --data_lst ${testset} --metrics ${metrics} --ckpt_folder ${ckpt_folder}
done

echo Evaluation finished at $(date)
