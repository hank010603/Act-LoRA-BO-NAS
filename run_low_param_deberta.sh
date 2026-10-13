#!/bin/bash
cd ~/adalora/Act-LoRA-BO-NAS
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dora_fisher_test

SEED=$1
GPU=$2
TASKS="${@:3}"

export CUDA_VISIBLE_DEVICES=$GPU

for TASK in $TASKS; do
  echo "===== Starting $TASK seed=$SEED (low param) ====="
  python3 -c "
import sys, argparse, torch
import importlib.util
spec = importlib.util.spec_from_file_location('run_bo_nas_v4_16', 'run_bo_nas_v4.16.py')
main_module = importlib.util.module_from_spec(spec)
sys.modules['run_bo_nas_v4_16'] = main_module
spec.loader.exec_module(main_module)

device = torch.device('cuda')
tokenizer = main_module.load_tokenizer('microsoft/deberta-v3-base', False)
raw = main_module.load_dataset('glue', '$TASK')
first_key, second_key = main_module.TASK_KEYS['$TASK']
def preprocess(examples):
    if second_key is None:
        return tokenizer(examples[first_key], truncation=True, padding='max_length', max_length=128)
    return tokenizer(examples[first_key], examples[second_key], truncation=True, padding='max_length', max_length=128)
raw = raw.map(preprocess, batched=True)
train_full = raw['train']
official_dev = raw['validation_matched'] if '$TASK' == 'mnli' else raw['validation']

args = argparse.Namespace(
    model_name='microsoft/deberta-v3-base', task_name='$TASK', seed=$SEED,
    local_files_only=False, full_train_epochs=main_module.TASK_EPOCHS['$TASK'],
)
train_inner, dev_inner = main_module.inner_split(train_full, argparse.Namespace(
    seed=$SEED, search_max_samples=30000, inner_dev_fraction=0.10, task_name='$TASK',
))

best_params, result = main_module.dynamic_pruning_bo_search_low_param(
    args, tokenizer, train_inner, dev_inner, train_full, official_dev, device,
    ['query_proj', 'key_proj', 'value_proj', 'attention.output.dense', 'intermediate.dense', 'output.dense'],
    n_trials=20,
)
print(f'TASK=$TASK SEED=$SEED BEST PARAMS:', best_params)
print(f'TASK=$TASK SEED=$SEED FINAL METRICS:', result['metrics'])
print(f'TASK=$TASK SEED=$SEED RANK ALLOCATION:', result.get('final_rank_allocation', 'NOT FOUND'))
"
  echo "===== Finished $TASK seed=$SEED ====="
done
