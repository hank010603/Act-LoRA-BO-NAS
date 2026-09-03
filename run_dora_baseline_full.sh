source ~/miniconda3/etc/profile.d/conda.sh
conda activate adalora_v4
cd ~/adalora/Act-LoRA-BO-NAS
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1

for TASK in sst2 qnli mrpc cola rte stsb qqp mnli; do
  for SEED in 42 1 2; do
    if [ -f "./results/${TASK}_dora_baseline_seed${SEED}/final_results.json" ]; then
      echo "===== Skip $TASK seed=$SEED ====="
      continue
    fi
    echo "===== Running $TASK seed=$SEED (DoRA) ====="
    python run_dora_baseline.py \
      --task_name $TASK \
      --seed $SEED \
      --use_gpu \
      --lr_candidates "5e-5,1e-4,3e-4,5e-4,1e-3" \
      --search_steps 300 \
      --output_dir ./results/${TASK}_dora_baseline_seed${SEED} \
      2>&1 | tee ./logs/${TASK}_dora_baseline_seed${SEED}.log
  done
done
echo "DoRA baseline (all tasks) finished."
