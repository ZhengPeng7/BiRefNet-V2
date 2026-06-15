#!/bin/bash
# Example: ./scripts/sub_inner.sh 0,1 1 $(basename "$(pwd)")
devices=${1}
N_RUNS=${2:-1}
task_name=${3:-$(basename "$(pwd)")}

p2p=/mnt/shared-storage-gpfs2/single-cell/zhengpeng
source ${p2p}/scripts/append_me_to_bashrc.sh

conda activate cv
export EVAL_BLOCKING=1   # rjob: eval+select in foreground, else the job reaps the bg eval
./scripts/train_test.sh ${devices} ${N_RUNS} ${task_name}

hostname
