#!/bin/bash
task_name=${1}
devices=${2}

p2p=/mnt/shared-storage-user/ma4agi-gpu/zhengpeng
source ${p2p}/scripts/append_me_to_bashrc.sh

conda activate cv
./scripts/train_test.sh ${task_name} ${devices}

hostname
