devices=${1:-0}
pred_root=${2:-e_preds}
resolutions=${3:-"config.size"}

# Determine ckpt_folder (same default as inference.py)
ckpt_folder=$(python3 -c "from glob import glob; import os; print(sorted(glob(os.path.join('ckpts', '*')))[-1])")

# Inference
# resolutions="1024x1024 None"
for resolution in ${resolutions}; do
    echo "Inferencing in resolution: ${resolution}."
    CUDA_VISIBLE_DEVICES=${devices} python inference.py --pred_root ${pred_root} --resolution ${resolution} --ckpt_folder ${ckpt_folder}
done

echo Inference finished at $(date)

# Evaluation (only evaluate predictions from current ckpt_folder)
task=$(python3 -m configs.config --print_task)
testsets=$(python3 -m configs.config --print_testsets)

testsets=(`echo ${testsets} | tr ',' ' '`) && testsets=${testsets[@]}
case "${task}" in
    'DIS5K') metrics='F+MAE+S+E+HCE' ;;
    'COD') metrics='F+WF+E+MAE+S' ;;
    'HRSOD') metrics='F+MAE+S+E' ;;
    'General') metrics='F+MAE+S' ;;
    'General-2K') metrics='F+MAE+S' ;;
    'Matting') metrics='SAD+mMSE+MAD+SAD_T+MSE_T+MAD_T+GRAD+CONN+S+F' ;;
    'PolypSeg') metrics='Dice+IoU+WF+S+E+MAE' ;;
esac

for testset in ${testsets}; do
    python eval.py --pred_root ${pred_root} --data_lst ${testset} --metrics ${metrics} --ckpt_folder ${ckpt_folder}
done

echo Evaluation finished at $(date)
