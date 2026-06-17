#!/bin/bash
# Example: ./scripts/train_test.sh 0,1 1 $(basename "$(pwd)")
# Each run: train + infer + background eval (overlaps the next run's train). After all runs,
# wait for every eval (poll markers) then select best — backgrounded (local) or foreground (rjob).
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
    # Background eval, SERIALIZED via marker chain: wait for the previous run's eval to finish
    # before starting this one, so only one eval.py touches the shared {testset}_eval.log at a
    # time. eval.py does an UNLOCKED read-modify-write of that log → concurrent evals race and
    # drop rows. Serializing still overlaps training (eval=CPU ∥ next run's train=GPU).
    ( if [ -n "${prev_method}" ]; then until [ -f ".eval_done/${prev_method}" ]; do sleep 5; done; fi
      bash scripts/eval.sh e_preds "ckpts/${method}"; touch ".eval_done/${method}" ) &
    prev_method="${method}"
done

# Once every per-run eval has finished (poll markers — cross-shell safe, no `wait` on PIDs), pick best.
wait_evals_then_select() {
    while [ "$(ls .eval_done | wc -l)" -lt "${#methods[@]}" ]; do sleep 10; done
    python3 tools/select_best_ckpt.py --overwrite
    rm -rf .eval_done
}
if [ "${EVAL_BLOCKING}" = "1" ]; then wait_evals_then_select; else wait_evals_then_select & fi

hostname
