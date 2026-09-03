source ~/miniconda3/etc/profile.d/conda.sh
conda activate adalora_v4
cd ~/adalora/Act-LoRA-BO-NAS
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

for TASK in sst2 qnli mrpc cola stsb qqp mnli; do
  if [ -f "./results/${TASK}_roberta_uniform_widelr_seed42/final_results.json" ]; then
    echo "===== Skip $TASK (already done) ====="
    continue
  fi
  echo "===== Running $TASK (uniform allocation baseline) ====="
  python run_bo_nas_v4.16.py \
    --model_name roberta-base \
    --task_name $TASK \
    --use_gpu \
    --seed 42 \
    --min_avg_rank 9 --max_avg_rank 9 \
    --min_module_rank 9 --max_module_rank 9 \
    --lr_search_min 1e-5 --lr_search_max 2e-4 \
    --enable_pruning --pruner_type median \
    --bo_time_budget_seconds 5400 \
    --output_dir ./results/${TASK}_roberta_uniform_widelr_seed42 \
    2>&1 | tee ./logs/${TASK}_roberta_uniform_widelr_seed42.log
done
echo "Uniform baseline (all tasks) finished."
