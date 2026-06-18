#!/bin/bash
# Example: ./scripts/train_test.sh 0,1 1 $(basename "$(pwd)")
# Per run: train + infer + background eval (overlaps next run's train); after all runs, wait evals then select best.
devices=${1:-"0"} && devices=${devices%%,} && devices=${devices##,}
N_RUNS=${2:-1}
task_name=${3:-$(basename "$(pwd)")}
EVAL_BLOCKING="${EVAL_BLOCKING:-0}"   # 1=select foreground (rjob-safe); 0=background (local). sub_inner.sh sets 1.

rm -rf .eval_done && mkdir -p .eval_done
methods=()
prev_method=""
for run_id in $(seq 0 $((N_RUNS - 1))); do
    method="${task_name}$( [ ${run_id} -gt 0 ] && echo "_${run_id}" )"
    bash scripts/train.sh ${method} ${devices}                             || { st=$?; echo "[train_test] train ${method} failed (${st})." >&2; exit ${st}; }
    bash scripts/infer.sh ${devices} e_preds config.size "ckpts/${method}" || { st=$?; echo "[train_test] infer ${method} failed (${st})." >&2; exit ${st}; }
    methods+=("${method}")
    # Eval backgrounded but SERIALIZED via marker chain: eval.py does an unlocked read-modify-write of
    # the shared {testset}_eval.log, so concurrent evals drop rows. Serial eval still overlaps GPU training.
    ( if [ -n "${prev_method}" ]; then until [ -f ".eval_done/${prev_method}" ]; do sleep 5; done; fi
      bash scripts/eval.sh e_preds "ckpts/${method}"; touch ".eval_done/${method}" ) &
    prev_method="${method}"
done

# After all evals finish (poll markers, cross-shell safe), select best.
wait_evals_then_select() {
    while [ "$(ls .eval_done | wc -l)" -lt "${#methods[@]}" ]; do sleep 10; done
    python3 tools/select_best_ckpt.py --overwrite --prune
    rm -rf .eval_done
}
if [ "${EVAL_BLOCKING}" = "1" ]; then wait_evals_then_select; else wait_evals_then_select & fi

hostname
