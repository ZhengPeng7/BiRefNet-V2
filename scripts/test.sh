devices=${1:-0}
pred_root=${2:-e_preds}
resolutions=${3:-"config.size"}

# Inference
# resolutions="1024x1024 None"
for resolution in ${resolutions}; do
    echo "Inferencing in resolution: ${resolution}."
    CUDA_VISIBLE_DEVICES=${devices} python inference.py --pred_root ${pred_root} --resolution ${resolution}
done

echo Inference finished at $(date)

# Evaluation
task=$(python3 -m configs.config --print_task)
testsets=$(python3 -m configs.config --print_testsets)

testsets=(`echo ${testsets} | tr ',' ' '`) && testsets=${testsets[@]}

for testset in ${testsets}; do
    python eval.py --pred_root ${pred_root} --data_lst ${testset} --metrics 'F+MAE+S'
done

echo Evaluation finished at $(date)
