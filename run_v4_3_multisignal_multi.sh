#!/bin/bash

TASKS=("sst2" "qnli" "mrpc" "cola" "rte")

for TASK in "${TASKS[@]}"
do
  echo "========================================="
  echo "Running v4.3 Multi-Signal Task: $TASK"
  echo "========================================="

  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python run_bo_nas_search_v4_3_multisignal_rank_predictor.py \
    --model_name microsoft/deberta-v3-base \
    --task_name $TASK \
    --prior_strategy multi_signal \
    --signal_w_act 0.4 \#!/bin/bash

TASKS=("mrpc" "cola" "rte")

mkdir -p logs

for TASK in "${TASKS[@]}"
do
  echo "========================================="
  echo "Running v4.3 Multi-Signal Task: $TASK"
  echo "========================================="

  OUT_DIR="./bo_nas_results_v4_3_multisignal_${TASK}_seed42"
  LOG_FILE="./logs/v4_3_multisignal_${TASK}_seed42.log"

  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python run_bo_nas_search_v4_3_multisignal_rank_predictor.py \
    --model_name microsoft/deberta-v3-base \
    --task_name $TASK \
    --prior_strategy multi_signal \
    --signal_w_act 0.4 \
    --signal_w_grad 0.4 \
    --signal_w_attn 0.2 \
    --seed 42 \
    --n_trials 20 \
    --n_startup 5 \
    --n_probe_samples 256 \
    --use_gpu \
    --output_dir "$OUT_DIR" \
    > "$LOG_FILE" 2>&1

  if [ $? -eq 0 ]; then
    echo "✅ Finished $TASK"
  else
    echo "❌ Failed $TASK, check $LOG_FILE"
  fi
done

echo "All selected tasks finished."
    --signal_w_grad 0.4 \
    --signal_w_attn 0.2 \
    --seed 42 \
    --n_trials 20 \
    --n_startup 5 \
    --n_probe_samples 256 \
    --use_gpu \
    --output_dir ./bo_nas_results_v4_3_multisignal_${TASK}_seed42

  echo "Finished $TASK"
done
