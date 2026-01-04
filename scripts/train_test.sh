#!/bin/bash
# Example: `scripts/train_test.sh 0,1 BiRefNetv2-DIS 0`

devices=${1:-"0"}
task_name=${2:-$(basename "$(pwd)")}

bash scripts/train.sh ${task_name} ${devices}

devices_test=${3:-0}
bash scripts/test.sh ${devices_test}

hostname
