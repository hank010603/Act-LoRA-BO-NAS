import sys
import torch

import importlib.util
spec = importlib.util.spec_from_file_location("run_bo_nas_v4_16", "run_bo_nas_v4.16.py")
main_module = importlib.util.module_from_spec(spec)
sys.modules["run_bo_nas_v4_16"] = main_module
spec.loader.exec_module(main_module)

model = main_module.make_lora(
    "roberta-base", "rte", ["query", "value"],
    alpha=16, dropout=0.1, fallback_rank=4,
    rank_pattern=None, local_only=False,
)

names, costs = main_module.discover_modules(model, ["query", "value"])
print(f"Discovered {len(names)} modules, rank=4 each -> {len(names)*4} total dimensions")

# Give B non-trivial, VARIED weights so some dimensions clearly matter
# more than others (needed to see top-k selection do something
# meaningful, not just pick arbitrarily among identical zeros).
torch.manual_seed(0)
for name, module in model.named_modules():
    if hasattr(module, "lora_B"):
        for adapter_name, b_linear in module.lora_B.items():
            torch.nn.init.normal_(b_linear.weight, std=0.02)

wrappers = main_module.wrap_model_with_masked_lora(model)
print(f"Wrapped {len(wrappers)} modules")

importance = main_module.compute_dimension_importance(wrappers)
print(f"\nComputed importance for {len(importance)} modules")
first_name = next(iter(importance))
print(f"Example scores ({first_name}): {importance[first_name]}")

# Total dimensions = 24 modules * 4 rank = 96. Ask for only half (48) to
# be kept, to clearly test the top-k selection logic.
total_dims = sum(s.shape[0] for s in importance.values())
target = total_dims // 2
print(f"\nTotal dimensions={total_dims}, target keep={target}")

result = main_module.apply_global_budget_mask(wrappers, importance, target)
print(f"\nResult: {result}")

# Verify: sum of masks across all wrappers should equal target
actual_sum = sum(int(w.mask.sum().item()) for w in wrappers.values())
print(f"\nActual sum of all masks: {actual_sum} (should equal target={target})")
print("\n=== TEST PASSED ===" if actual_sum == target else "\n=== TEST FAILED ===")
