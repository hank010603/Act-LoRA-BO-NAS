#!/bin/bash

set -e

export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=0
export CUDA_VISIBLE_DEVICES=0

MODEL="microsoft/deberta-v3-base"
SCRIPT="run_bo_nas_search_v4_2_layerwise_search.py"

TASKS=(
    #"sst2"
    "qnli"
    "rte"
    "cola"
    "mrpc"
)

for TASK in "${TASKS[@]}"
do
    echo ""
    echo "========================================="
    echo "Running Task: $TASK"
    echo "========================================="

    python $SCRIPT \
        --model_name $MODEL \
        --task_name $TASK \
        --n_trials 20 \
        --n_startup 5 \
        --n_probe_samples 256 \
        --use_gpu \
        --output_dir ./bo_nas_results_v4_2_deberta_${TASK}

    echo "✅ Finished $TASK"
done

echo ""
echo "🎉 ALL TASKS FINISHED"