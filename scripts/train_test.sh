#!/bin/bash
# Example: `setsid nohup ./train_test.sh BiRefNetv2-DIS 0,1,2,3,4,5,6,7 0 &>nohup.log &`

method=${1:-"BiRefNetv2"}
devices=${2:-"0"}

bash scripts/train.sh ${method} ${devices}

devices_test=${3:-0}
bash scripts/test.sh ${devices_test}

hostname
