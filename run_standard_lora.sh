source ~/miniconda3/etc/profile.d/conda.sh
conda activate adalora_v4
cd ~/adalora/Act-LoRA-BO-NAS
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2

for TASK in sst2 qnli mrpc cola rte stsb qqp mnli; do
  for SEED in 42 1 2; do
    if [ -f "./results/${TASK}_standard_lora_seed${SEED}/final_results.json" ]; then
      echo "===== Skip $TASK seed=$SEED ====="
      continue
    fi
    echo "===== Running $TASK seed=$SEED (standard LoRA, fixed hparams, no BO) ====="
    python run_bo_nas_v4.16.py \
      --model_name roberta-base \
      --task_name $TASK \
      --use_gpu \
      --seed $SEED \
      --min_avg_rank 9 --max_avg_rank 9 \
      --min_module_rank 9 --max_module_rank 9 \
      --n_trials 1 \
      --lr_search_min 4e-4 --lr_search_max 4.01e-4 \
      --output_dir ./results/${TASK}_standard_lora_seed${SEED} \
      2>&1 | tee ./logs/${TASK}_standard_lora_seed${SEED}.log
  done
done
echo "Standard LoRA (fixed hparams) finished."
