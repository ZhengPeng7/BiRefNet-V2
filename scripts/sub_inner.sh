#!/bin/bash
devices=${1}
task_name=${2}

p2p_sc=/mnt/shared-storage-gpfs2/single-cell/zhengpeng
source ${p2p_sc}/scripts/append_me_to_bashrc.sh

conda activate cv
./scripts/train_test.sh ${devices} ${task_name}

hostname
