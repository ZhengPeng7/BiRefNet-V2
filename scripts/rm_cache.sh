#!/bin/bash
# Example: ./scripts/rm_cache.sh
rm \=10.1
rm -rf __pycache__ */__pycache__ */*/__pycache__

# Val
rm -r tmp*
rm -r e_preds/

# Train
rm slurm*
rm -r ckpts
rm nohup.out*
rm nohup.log*

# Eval
rm -r tmp*
rm -r e_logs/

# System
rm core-*-python-*

# Inference cache
rm -rf images_todo/
rm -rf predictions/

# Tools cache
# rm -rf tools/vis_res/tmp

clear
