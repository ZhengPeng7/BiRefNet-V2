#!/bin/bash
# Example: `./scripts/train_test.sh 0,1 3 $(basename "$(pwd)")`
# Infer now uses ALL devices in parallel (sharded), eval runs in background.

devices=${1:-"0"} && devices=${devices%%,} && devices=${devices##,}
N_RUNS=${2:-1}
task_name=${3:-$(basename "$(pwd)")}

# Eval runs in background after each train+infer, overlapping CPU eval with the next
# iteration's GPU training. Only one eval runs at a time: eval.py does a
# read-modify-write per row on <testset>_eval.log (keyed by method_name), so two
# concurrent evals on the same log could lose a row. The wait below serializes them.
prev_eval_pid=
pipeline_status=0
for run_id in $(seq 0 $((N_RUNS - 1))); do
    method="${task_name}$( [ ${run_id} -gt 0 ] && echo "_${run_id}" )"
    bash scripts/train.sh ${method} ${devices}
    st=$?
    if [ ${st} -ne 0 ]; then
        echo "[train_test.sh] train failed for ${method} (exit ${st}); stopping pipeline." >&2
        pipeline_status=${st}
        break
    fi
    bash scripts/infer.sh ${devices} e_preds config.size "ckpts/${method}"
    st=$?
    if [ ${st} -ne 0 ]; then
        echo "[train_test.sh] inference failed for ${method} (exit ${st}); stopping pipeline." >&2
        pipeline_status=${st}
        break
    fi

    [ -n "${prev_eval_pid}" ] && wait "${prev_eval_pid}"
    bash scripts/eval.sh e_preds "ckpts/${method}" &
    prev_eval_pid=$!
done

# Wait for the last eval before ranking + cleanup; required so the rjob host keeps
# the eval children attached until they finish (rather than orphaning them at exit).
[ -n "${prev_eval_pid}" ] && wait "${prev_eval_pid}"

if [ ${pipeline_status} -ne 0 ]; then
    echo "[train_test.sh] upstream failure (exit ${pipeline_status}); skipping select_best_ckpt ranking/pruning (pruning on garbage evals could delete good ckpts)." >&2
    hostname
    exit ${pipeline_status}
fi

# Rank all runs/epochs, keep top-N checkpoints, prune the rest to save disk.
python3 tools/select_best_ckpt.py --overwrite

hostname
