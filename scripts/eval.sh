#!/bin/bash
# Example: ./scripts/eval.sh e_preds ckpts/BiRefNet2
# CPU-only evaluation. Testsets run as SERIAL STAGES; inside a stage, EVAL_LANES
# parallel lanes split the ckpt list into disjoint shards (each lane writes its own
# transient .eval_parts/ table -> no shared mutable file, no locking), then a barrier
# waits for all lanes and a single-process merge rebuilds the canonical
# e_results/{testset}_eval.log (byte-deterministic regardless of lane timing).
#   EVAL_LANES   (default 4): lanes per stage; 1 = legacy fully-serial behavior
#   EVAL_WORKERS (default 8): metric workers per lane; LANES x WORKERS ~= free cores
#     (leave ~8 cores for the training dataloaders when eval overlaps a training run)
# Lane consoles (progress bars / status lines) go to e_logs/{testset}_eval_{k}.log;
# the terminal shows only stage-level status plus each merged result table.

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

EVAL_LANES="${EVAL_LANES:-4}"
EVAL_WORKERS="${EVAL_WORKERS:-8}"

for testset in ${testsets}; do
    if [ "${EVAL_LANES}" -le 1 ]; then
        python eval.py --pred_root ${pred_root} --data_lst ${testset} --metrics ${metrics} --ckpt_folder ${ckpt_folder} --num_workers ${EVAL_WORKERS}
    else
        mkdir -p e_logs
        echo "[eval] ${testset}: ${EVAL_LANES} lanes x ${EVAL_WORKERS} workers ($(date +%H:%M:%S))"
        pids=()
        for k in $(seq 1 "${EVAL_LANES}"); do
            python eval.py --pred_root ${pred_root} --data_lst ${testset} --metrics ${metrics} --ckpt_folder ${ckpt_folder} \
                --num_workers ${EVAL_WORKERS} --shard "${k}/${EVAL_LANES}" \
                > "e_logs/${testset}_eval_${k}.log" 2>&1 &
            pids+=($!)
        done
        st=0
        for pid in "${pids[@]}"; do wait "${pid}" || st=$?; done   # stage barrier
        [ "${st}" -ne 0 ] && echo "[eval] ${testset}: a lane exited ${st} (see e_logs/); merging finished shards." >&2
        python eval.py --pred_root ${pred_root} --data_lst ${testset} --metrics ${metrics} --ckpt_folder ${ckpt_folder} --merge
    fi
done

echo Evaluation finished at $(date)
