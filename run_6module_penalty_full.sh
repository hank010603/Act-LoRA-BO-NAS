source ~/miniconda3/etc/profile.d/conda.sh
conda activate dora_fisher_test
cd ~/adalora/Act-LoRA-BO-NAS
export FULL_MODULE_SCOPE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1

for TASK in sst2 qnli mrpc cola rte stsb qqp mnli; do
  for SEED in 42 1 2; do
    if [ -f "./results/${TASK}_6module_penalty_seed${SEED}/final_results.json" ]; then
      echo "===== Skip $TASK seed=$SEED ====="
      continue
    fi
    echo "===== Running $TASK seed=$SEED (6-module, tuned penalty) ====="
    python run_bo_nas_v4.16.py \
      --model_name roberta-base \
      --task_name $TASK \
      --use_gpu \
      --seed $SEED \
      --reference_avg_rank 2 \
      --param_penalty_weight 0.3 \
      --lr_search_min 1e-5 --lr_search_max 2e-4 \
      --enable_score_shrinkage \
      --enable_adaptive_curvature \
      --enable_redundancy_aware_allocation \
      --enable_pruning --pruner_type median \
      --bo_time_budget_seconds 5400 \
      --output_dir ./results/${TASK}_6module_penalty_seed${SEED} \
      2>&1 | tee ./logs/${TASK}_6module_penalty_seed${SEED}.log
  done
done
echo "6-module (tuned penalty) all tasks finished."
