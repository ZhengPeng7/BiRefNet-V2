#!/bin/bash
# Example: ./scripts/train_test.sh 0,1 1 $(basename "$(pwd)")
# Train + infer each run, then eval all runs and pick the best checkpoint.
devices=${1:-"0"} && devices=${devices%%,} && devices=${devices##,}
N_RUNS=${2:-1}
task_name=${3:-$(basename "$(pwd)")}
EVAL_BLOCKING="${EVAL_BLOCKING:-0}"   # 1=eval+select foreground (rjob-safe); 0=background (local). sub_inner.sh sets 1.

methods=()
for run_id in $(seq 0 $((N_RUNS - 1))); do
    method="${task_name}$( [ ${run_id} -gt 0 ] && echo "_${run_id}" )"
    bash scripts/train.sh ${method} ${devices}                             || { st=$?; echo "[train_test] train ${method} failed (${st})." >&2; exit ${st}; }
    bash scripts/infer.sh ${devices} e_preds config.size "ckpts/${method}" || { st=$?; echo "[train_test] infer ${method} failed (${st})." >&2; exit ${st}; }
    methods+=("${method}")
done

eval_and_select() {
    for m in "${methods[@]}"; do bash scripts/eval.sh e_preds "ckpts/${m}"; done
    python3 tools/select_best_ckpt.py --overwrite
}
if [ "${EVAL_BLOCKING}" = "1" ]; then eval_and_select; else eval_and_select & fi

hostname
