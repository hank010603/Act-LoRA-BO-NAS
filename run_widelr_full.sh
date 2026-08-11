source ~/miniconda3/etc/profile.d/conda.sh
conda activate adalora_v4
cd ~/adalora/Act-LoRA-BO-NAS
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

for TASK in sst2 qnli mrpc stsb mnli; do
  for SEED in 42 1 2; do
    echo "===== Running $TASK seed=$SEED (widened LR range) ====="
    python run_bo_nas_v4.9.py \
      --model_name roberta-base \
      --task_name $TASK \
      --use_gpu \
      --seed $SEED \
      --min_avg_rank 9 --max_avg_rank 9 \
      --lr_search_min 1e-5 --lr_search_max 2e-4 \
      --enable_score_shrinkage \
      --enable_adaptive_curvature \
      --enable_redundancy_aware_allocation \
      --enable_pruning --pruner_type median \
      --bo_time_budget_seconds 5400 \
      --output_dir ./results/${TASK}_roberta_widelr_seed${SEED} \
      2>&1 | tee ./logs/${TASK}_roberta_widelr_seed${SEED}.log
  done
done

echo "Wide-LR search (remaining 5 tasks) finished."
