#!/bin/bash
# Profile a training run: wraps Trainer with PerformanceProfiler (utils/logger.py) and prints
# a timing/throughput report to the training log every ~100 steps. Same arguments as train.sh.
#   Usage:  bash scripts/profile_train.sh RUN_NAME GPU_IDS
#   Example: bash scripts/profile_train.sh profile_check 0,1
# Stop it (Ctrl-C) once enough report windows are printed; it is a normal training otherwise.
PROFILE_TRAINING=1 bash "$(dirname "${BASH_SOURCE[0]}")/train.sh" "$@"
