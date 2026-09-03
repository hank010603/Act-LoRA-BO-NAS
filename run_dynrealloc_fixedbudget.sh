source ~/miniconda3/etc/profile.d/conda.sh
conda activate adalora_v4
cd ~/adalora/Act-LoRA-BO-NAS
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

for TASK in rte cola; do
  for SEED in 42 1 2; do
    if [ -f "./results/${TASK}_roberta_dynrealloc_fixedbudget_seed${SEED}/final_results.json" ]; then
      echo "===== Skip $TASK seed=$SEED (already done) ====="
      continue
    fi
    echo "===== Running $TASK seed=$SEED (dynamic reallocation, fixed budget) ====="
    python run_bo_nas_v4.16.py \
      --model_name roberta-base \
      --task_name $TASK \
      --use_gpu \
      --seed $SEED \
      --min_avg_rank 9 --max_avg_rank 9 \
      --lr_search_min 1e-5 --lr_search_max 2e-4 \
      --enable_dynamic_reallocation \
      --reallocation_checkpoints "0.3,0.6" \
      --enable_score_shrinkage \
      --enable_adaptive_curvature \
      --enable_redundancy_aware_allocation \
      --enable_pruning --pruner_type median \
      --bo_time_budget_seconds 5400 \
      --output_dir ./results/${TASK}_roberta_dynrealloc_fixedbudget_seed${SEED} \
      2>&1 | tee ./logs/${TASK}_roberta_dynrealloc_fixedbudget_seed${SEED}.log
  done
done

echo "Dynamic reallocation (fixed budget) experiment finished."
