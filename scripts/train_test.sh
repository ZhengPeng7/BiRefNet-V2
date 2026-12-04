#!/bin/bash
# Example: ./scripts/train_test.sh 0,1 1 $(basename "$(pwd)")
# Per run: train + infer + background eval+select (overlaps next run's train).
devices=${1:-"0"} && devices=${devices%%,} && devices=${devices##,}
N_RUNS=${2:-1}
task_name=${3:-$(basename "$(pwd)")}
EVAL_BLOCKING="${EVAL_BLOCKING:-0}"   # 1=wait for eval chain before exit (batch jobs that end with the main process); 0=return early (local).

eval_pids=()
prev_eval_pid=""
for run_id in $(seq 0 $((N_RUNS - 1))); do
    method="${task_name}$( [ ${run_id} -gt 0 ] && echo "_${run_id}" )"
    bash scripts/train.sh ${method} ${devices}                             || { st=$?; echo "[train_test] train ${method} failed (${st})." >&2; exit ${st}; }
    bash scripts/infer.sh ${devices} e_preds config.size "ckpts/${method}" || { st=$?; echo "[train_test] infer ${method} failed (${st})." >&2; exit ${st}; }
    # Eval backgrounded but SERIALIZED via PID chain: eval.py does an unlocked read-modify-write of
    # the shared {testset}_eval.log, so concurrent evals drop rows. Serial eval still overlaps GPU training.
    # Select+prune after EVERY eval bounds the ckpt-disk peak per run; an interim prune can never delete
    # a final top-N ckpt (a method's mean is fixed once evaluated: below interim cutoff => below final cutoff).
    ( if [ -n "${prev_eval_pid}" ]; then while kill -0 "${prev_eval_pid}" 2>/dev/null; do sleep 5; done; fi
      bash scripts/eval.sh e_preds "ckpts/${method}"
      python3 tools/select_best_ckpt.py --overwrite --prune ) &
    prev_eval_pid=$!
    eval_pids+=("${prev_eval_pid}")
done

# Batch jobs must not return while the eval chain still runs (the job wrapper would reap it).
if [ "${EVAL_BLOCKING}" = "1" ]; then wait "${eval_pids[@]}"; fi

hostname
