#!/bin/bash
GPU_num=${1:-1}
group_suffix=${2:-'large'}
group_GPU=ma4agi${group_suffix}_gpu
work_dir=${3:-$(pwd)}
task_name=$(basename "${work_dir}")
devices=$(seq -s, 0 $(( GPU_num - 1 )))
group_filesystem=ma4agi-gpu
rjob_name=rjob-p-${task_name}


rjob delete ${rjob_name} || true
rjob submit --name=${rjob_name} --gpu=${GPU_num} --memory=$(( GPU_num * 200000)) --cpu=$(( GPU_num * 20 )) \
    --charged-group=${group_GPU} --task-type=normal \
    --priority=9 --backoff_limit 5 --restart-policy=restartjobonfailure \
    --mount=gpfs://gpfs1/${group_filesystem}:/mnt/shared-storage-user/${group_filesystem} \
    --mount=gpfs://gpfs2/single-cell:/mnt/shared-storage-gpfs2/single-cell \
    --image=registry.h.pjlab.org.cn/ailab-ma4agi-ma4agi_gpu/zhengpeng:peng-sc-20251210082710 \
    --enable-sshd --private-machine=group --custom-resources brainpp.cn/fuse=1 \
    --host-network=true --auto-restart=always --gang-start=true -e DISTRIBUTED_JOB=true \
    -- bash -exc "
        cd ${work_dir}
        bash ./scripts/sub_inner.sh ${devices} ${task_name}
    "
