import sys
import argparse
import torch

import importlib.util
spec = importlib.util.spec_from_file_location("run_bo_nas_v4_16", "run_bo_nas_v4.16.py")
main_module = importlib.util.module_from_spec(spec)
sys.modules["run_bo_nas_v4_16"] = main_module
spec.loader.exec_module(main_module)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

tokenizer = main_module.load_tokenizer("roberta-base", False)

raw = main_module.load_dataset("glue", "rte")
first_key, second_key = main_module.TASK_KEYS["rte"]

def preprocess(examples):
    return tokenizer(examples[first_key], examples[second_key], truncation=True, padding="max_length", max_length=128)

raw = raw.map(preprocess, batched=True)
train_full = raw["train"].select(range(200))  # tiny subset for smoke test
official_dev = raw["validation"].select(range(50))

args = argparse.Namespace(
    model_name="roberta-base",
    task_name="rte",
    seed=42,
    local_files_only=False,
    full_train_epochs=1,
    mask_update_interval=5,
)

hyperparameters = {
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "learning_rate": 4e-5,
    "head_lr_multiplier": 15.0,
    "weight_decay": 0.01,
}

model, result = main_module.dynamic_pruning_train(
    args, tokenizer, train_full, official_dev, device,
    ["query", "value"],
    initial_rank=6,
    target_avg_rank=4,
    hyperparameters=hyperparameters,
)

print("\n=== SMOKE TEST RESULT ===")
print(f"metrics: {result['metrics']}")
print(f"mask_update_log entries: {len(result['mask_update_log'])}")
print(f"final budget: {result['mask_update_log'][-1] if result['mask_update_log'] else 'none'}")

final_units = sum(int(w.mask.sum().item()) for w in result['wrappers'].values())
print(f"final actual total mask units: {final_units} (target was {result['target_total_units']})")

print("\n=== TEST PASSED ===" if 'eval_accuracy' in result['metrics'] or 'accuracy' in str(result['metrics']) else "\n=== CHECK METRICS FORMAT ===")
