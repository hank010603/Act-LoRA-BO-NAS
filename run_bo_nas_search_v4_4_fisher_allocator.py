#!/usr/bin/env python3
"""
Act-LoRA-BO-NAS v4.4
=====================
Warm-up Fisher LoRA + uncertainty-calibrated, module-level, exact-budget rank allocation.

What is different from v4.2 / v4.3?
-------------------------------------
1) Warm-up before measuring importance
   A small uniform LoRA adapter is trained for `--warmup_steps` updates. This avoids
   using gradients from a randomly initialized classification head.

2) Module-level Fisher proxy
   For each actual LoRA target projection m (e.g., query/key/value projection), we
   collect the task-loss sensitivity proxy:

       F_m = E[ mean(x_m^2) * mean((dL/dy_m)^2) ]

   where x_m is the module input and y_m is the module output. Padding positions are
   excluded when an attention mask is available.

3) Uncertainty calibration
   Importance is a lower-confidence score over probe batches:

       LCB_m = mean(log(F_m + eps)) - lambda * SE(log(F_m + eps))

   This prevents one noisy large gradient from assigning most of the rank to a module.

4) Exact parameter-budget allocator
   A dynamic program allocates an integer rank to every target module under a fixed
   LoRA-only parameter budget. The utility is concave (score * sqrt(rank)), which
   discourages all capacity being placed in a few upper layers.

5) Smaller BO space
   Rank architecture is fixed by the Fisher allocator. Optuna searches only:
       learning_rate, lora_alpha, lora_dropout

Important experimental note
---------------------------
For a rigorous paper, use a held-out inner-dev split for BO and reserve the GLUE
validation split for the final once-only evaluation. This script preserves the
project's existing protocol by default, but exposes `--bo_train_fraction` so you
can later implement an inner split without changing the core allocator.

Recommended first smoke test (no BO / no full training):

CUDA_VISIBLE_DEVICES=0 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PYTHONUNBUFFERED=1 \
python -u run_bo_nas_search_v4_4_fisher_allocator.py \
  --model_name microsoft/deberta-v3-base --task_name sst2 --use_gpu \
  --warmup_steps 100 --n_probe_samples 128 --allocation_only \
  --output_dir ./v44_sst2_allocation_check

Then a compact experiment:

CUDA_VISIBLE_DEVICES=0 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PYTHONUNBUFFERED=1 \
python -u run_bo_nas_search_v4_4_fisher_allocator.py \
  --model_name microsoft/deberta-v3-base --task_name sst2 --use_gpu \
  --warmup_steps 200 --n_probe_samples 256 --n_trials 6 --n_startup 3 \
  --output_dir ./bo_nas_results_v4_4_fisher_sst2_seed42
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import reduce
from math import gcd
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Avoid the RTX 4090 multi-GPU P2P / IB initialization failure. The recommended
# command still uses CUDA_VISIBLE_DEVICES=0 for deterministic, single-GPU debug runs.
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
os.environ.setdefault("HF_DATASETS_OFFLINE", "0")

# Remove a local loralib directory from import resolution if a project copy exists.
loralib_path = os.path.join(os.path.dirname(__file__), "loralib")
if loralib_path in sys.path:
    sys.path.remove(loralib_path)
if "loralib" in sys.modules:
    del sys.modules["loralib"]

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import evaluate
from datasets import Dataset, load_dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EvalPrediction,
    Trainer,
    TrainingArguments,
    default_data_collator,
    get_cosine_schedule_with_warmup,
    set_seed,
)

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError as exc:  # pragma: no cover - runtime dependency guard
    raise SystemExit(f"Optuna is required: {exc}")

try:
    import peft
    from peft import LoraConfig, TaskType, get_peft_model
except ImportError as exc:  # pragma: no cover - runtime dependency guard
    raise SystemExit(f"PEFT is required: {exc}")

LOGGER = logging.getLogger("v4_4")
EPS = 1e-12
ADAPTER_NAME = "default"

print("=" * 88)
print("🔧 Import Configuration  [v4.4.1 — Warm-up Fisher + Exact-Budget Module LoRA]")
print("=" * 88)
print(f"✅ Torch : {torch.__version__}")
print(f"✅ PEFT  : {peft.__version__}")
print(f"✅ Optuna: {optuna.__version__}")
print("=" * 88 + "\n")


# =============================================================================
# Task configuration
# =============================================================================
TASK_TO_KEYS: Dict[str, Tuple[str, Optional[str]]] = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

TASK_EPOCHS: Dict[str, int] = {
    "cola": 20,
    "rte": 20,
    "mrpc": 15,
    "stsb": 10,
    "qnli": 8,
    "sst2": 5,
    "mnli": 5,
    "qqp": 5,
}

TASK_BO_STEPS: Dict[str, int] = {
    "cola": 1600,
    "rte": 1600,
    "mrpc": 1200,
    "stsb": 1000,
    "qnli": 1000,
    "sst2": 700,
    "mnli": 700,
    "qqp": 700,
}

NO_LABEL_SMOOTHING_TASKS = {"cola", "rte", "mrpc"}

# This is LoRA-only parameter budget, NOT all trainable parameters. For DeBERTa-v3-base
# q/k/v modules, 294,912 = 192 rank-units * (768 + 768).
DEFAULT_LORA_PARAM_BUDGET: Dict[str, int] = {
    "sst2": 294_912,
    "mnli": 294_912,
    "mrpc": 294_912,
    "qqp": 294_912,
    "qnli": 294_912,
    "rte": 294_912,
    "cola": 294_912,
    "stsb": 294_912,
}

# Kept only as an external baseline reference. It must never be mixed with
# all-trainable counts that include classifier parameters.
TASK_REFERENCE_SCORES: Dict[str, float] = {
    "sst2": 0.960,
    "mnli": 0.899,
    "mrpc": 0.902,
    "qqp": 0.921,
    "qnli": 0.937,
    "rte": 0.875,
    "cola": 0.685,
    "stsb": 0.922,
}


# =============================================================================
# General helpers
# =============================================================================
def resolve_target_modules(model_name: str) -> List[str]:
    """Return candidate PEFT target-module suffixes for a supported backbone."""
    name = model_name.lower()
    if "deberta-v3" in name or ("deberta" in name and "v3" in name):
        # pos_query_proj is included when the PEFT version / model exposes it. The
        # canonical discovery stage will only allocate ranks to modules that exist.
        return ["query_proj", "key_proj", "value_proj", "pos_query_proj"]
    if "deberta" in name:
        return ["in_proj", "pos_proj", "pos_q_proj"]
    return ["query", "value"]


def get_num_hidden_layers(model_name: str, local_files_only: bool = False) -> int:
    try:
        return int(
            AutoConfig.from_pretrained(model_name, local_files_only=local_files_only).num_hidden_layers
        )
    except Exception:
        return 24 if "large" in model_name.lower() else 12


def get_num_labels(task_name: str) -> int:
    if task_name == "stsb":
        return 1
    return 3 if task_name == "mnli" else 2


def get_metric_names(task_name: str) -> Tuple[str, str]:
    """Return (metric key emitted by evaluate, Trainer metric key)."""
    if task_name == "stsb":
        return "pearson", "eval_pearson"
    if task_name == "cola":
        return "matthews_correlation", "eval_matthews_correlation"
    if task_name in {"mrpc", "qqp"}:
        return "f1", "eval_f1"
    return "accuracy", "eval_accuracy"


def load_tokenizer_with_fallback(model_name: str, local_files_only: bool = False):
    for use_fast in (True, False):
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, use_fast=use_fast, local_files_only=local_files_only
            )
            print(f"[Tokenizer] Loaded ({'fast' if use_fast else 'slow'})")
            return tokenizer
        except Exception as exc:
            print(f"[Tokenizer Warning] {'fast' if use_fast else 'slow'} failed: {exc}")
    if "deberta" in model_name.lower():
        from transformers import DebertaV2Tokenizer

        tokenizer = DebertaV2Tokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        print("[Tokenizer] Loaded DebertaV2Tokenizer fallback")
        return tokenizer
    raise RuntimeError("Tokenizer loading failed for both fast and slow versions.")


def canonical_module_name(name: str) -> str:
    """Translate PEFT-wrapper module names into raw-backbone LoraConfig keys."""
    value = str(name)
    prefixes = (
        "base_model.model.base_model.model.",
        "base_model.model.",
        "base_model.",
        "model.",
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if value.startswith(prefix):
                value = value[len(prefix):]
                changed = True
                break
    return value


def print_param_summary(model: nn.Module, label: str) -> Tuple[int, int]:
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
    else:
        trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
        total = sum(param.numel() for param in model.parameters())
    ratio = 100.0 * trainable / total if total else 0.0
    print(f"\n📐 [{label}] Parameter Summary")
    print(f"   Trainable : {trainable:>12,}  ({ratio:.4f}%)")
    print(f"   Total     : {total:>12,}")
    print(f"   Frozen    : {total - trainable:>12,}")
    return int(trainable), int(total)


def safe_empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def make_base_model(
    model_name: str,
    task_name: str,
    local_files_only: bool,
) -> nn.Module:
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=get_num_labels(task_name),
        finetuning_task=task_name,
        local_files_only=local_files_only,
    )
    return AutoModelForSequenceClassification.from_pretrained(
        model_name, config=config, local_files_only=local_files_only
    )


def make_peft_model(
    model_name: str,
    task_name: str,
    target_modules: Sequence[str],
    lora_alpha: int,
    lora_dropout: float,
    fallback_rank: int,
    rank_pattern: Optional[Mapping[str, int]],
    local_files_only: bool,
) -> nn.Module:
    """Build a clean base model and inject a verified fixed-rank LoRA adapter."""
    base = make_base_model(model_name, task_name, local_files_only)
    # PEFT 0.7.1 expects rank_pattern to be a dictionary when the argument is
    # present.  Passing rank_pattern=None triggers an AttributeError during
    # adapter injection, so omit the keyword completely for uniform warm-up.
    config_kwargs = {
        "task_type": TaskType.SEQ_CLS,
        "r": int(fallback_rank),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "target_modules": list(target_modules),
    }
    if rank_pattern:
        config_kwargs["rank_pattern"] = dict(rank_pattern)

    config = LoraConfig(**config_kwargs)
    model = get_peft_model(base, config)
    configure_trainable_head(model)
    return model


def configure_trainable_head(model: nn.Module) -> None:
    """Keep classifier head trainable while excluding pooler as in the existing project."""
    for name, parameter in model.named_parameters():
        lowered = name.lower()
        if "classifier" in lowered or ".score" in lowered or lowered.endswith("score.weight"):
            parameter.requires_grad = True
        if "pooler" in lowered:
            parameter.requires_grad = False


def get_lora_adapter_tensors(module: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
        raise AttributeError("Module has no LoRA A/B tensors.")
    adapter = ADAPTER_NAME
    if adapter not in module.lora_A:
        adapter = next(iter(module.lora_A.keys()))
    if adapter not in module.lora_B:
        raise KeyError(f"LoRA B tensor missing adapter '{adapter}'.")
    return module.lora_A[adapter].weight, module.lora_B[adapter].weight


def summarize_rank_pattern(rank_pattern: Mapping[str, int]) -> str:
    if not rank_pattern:
        return "empty"
    counts: Dict[int, int] = defaultdict(int)
    for rank in rank_pattern.values():
        counts[int(rank)] += 1
    return ", ".join(f"r={rank}: {count} modules" for rank, count in sorted(counts.items()))


def discover_lora_target_modules(
    peft_model: nn.Module,
    candidate_suffixes: Sequence[str],
) -> Tuple[List[str], Dict[str, int]]:
    """Discover actual adapter modules and their per-rank parameter costs."""
    names: List[str] = []
    costs: Dict[str, int] = {}
    suffixes = tuple(candidate_suffixes)

    for name, module in peft_model.named_modules():
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        canonical = canonical_module_name(name)
        if not canonical.endswith(suffixes):
            continue
        try:
            a_weight, b_weight = get_lora_adapter_tensors(module)
        except Exception:
            continue
        # LoRA A: [r, in_features]; B: [out_features, r]
        per_rank_cost = int(a_weight.shape[1] + b_weight.shape[0])
        names.append(canonical)
        costs[canonical] = per_rank_cost

    names = sorted(set(names))
    costs = {name: costs[name] for name in names}
    if not names:
        raise RuntimeError(
            "No actual LoRA modules were discovered. Check target_modules and PEFT version."
        )
    return names, costs


def verify_lora_rank_pattern(
    model: nn.Module,
    planned_rank_pattern: Mapping[str, int],
    label: str,
) -> Dict[str, Any]:
    """Fail loudly unless actual LoRA A/B matrix shapes equal the planned rank pattern."""
    if not planned_rank_pattern:
        raise RuntimeError(f"[{label}] Empty rank_pattern cannot be verified.")

    planned = {canonical_module_name(k): int(v) for k, v in planned_rank_pattern.items()}
    actual: Dict[str, int] = {}
    lora_only_params = 0
    errors: List[str] = []

    for name, module in model.named_modules():
        canonical = canonical_module_name(name)
        if canonical not in planned:
            continue
        try:
            a_weight, b_weight = get_lora_adapter_tensors(module)
        except Exception as exc:
            errors.append(f"{canonical}: cannot read LoRA tensors ({exc})")
            continue

        a_rank = int(a_weight.shape[0])
        b_rank = int(b_weight.shape[1])
        expected = planned[canonical]
        if a_rank != b_rank:
            errors.append(f"{canonical}: A rank {a_rank} != B rank {b_rank}")
        if a_rank != expected:
            errors.append(f"{canonical}: expected r={expected}, actual r={a_rank}")
        actual[canonical] = a_rank
        lora_only_params += int(a_weight.numel() + b_weight.numel())

    missing = sorted(set(planned) - set(actual))
    if missing:
        errors.extend(f"{name}: planned module missing from final model" for name in missing)

    extras = sorted(set(actual) - set(planned))
    if extras:
        errors.extend(f"{name}: unexpected matched module" for name in extras)

    if errors:
        joined = "\n  - ".join(errors)
        raise RuntimeError(f"[{label}] Rank verification failed:\n  - {joined}")

    result = {
        "num_modules": len(actual),
        "rank_pattern": actual,
        "rank_summary": summarize_rank_pattern(actual),
        "lora_only_params": int(lora_only_params),
    }
    print(
        f"   [Rank Verify] ✅ {label}: {result['num_modules']} modules, "
        f"{result['rank_summary']}, LoRA-only params={lora_only_params:,}"
    )
    return result


def clean_tensor_batch(batch: Mapping[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    """Keep only model inputs, move them to device, and normalize label -> labels."""
    allowed = {
        "input_ids",
        "attention_mask",
        "token_type_ids",
        "position_ids",
        "inputs_embeds",
        "labels",
        "label",
    }
    out: Dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if key not in allowed or not isinstance(value, torch.Tensor):
            continue
        mapped = "labels" if key == "label" else key
        out[mapped] = value.to(device)
    return out


def model_metric_function(task_name: str):
    metric = evaluate.load("glue", task_name)
    is_regression = task_name == "stsb"

    def compute_metrics(prediction: EvalPrediction) -> Dict[str, float]:
        logits = prediction.predictions
        preds = np.squeeze(logits) if is_regression else np.argmax(logits, axis=1)
        return metric.compute(predictions=preds, references=prediction.label_ids)

    return compute_metrics


def dataset_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=default_data_collator,
        num_workers=0,
    )


# =============================================================================
# Warm-up Fisher measurement
# =============================================================================
@dataclass
class FisherModuleStats:
    module_name: str
    per_rank_cost: int
    fisher_values: List[float]
    activation_energy_values: List[float]
    gradient_energy_values: List[float]
    log_fisher_mean: float
    log_fisher_se: float
    lcb: float
    calibrated_score: float


class WarmupFisherMeasurer:
    """Uniform-LoRA warm-up followed by module-output Fisher proxy collection."""

    def __init__(
        self,
        *,
        model_name: str,
        task_name: str,
        target_modules: Sequence[str],
        train_dataset: Dataset,
        device: torch.device,
        local_files_only: bool,
        warmup_rank: int,
        warmup_alpha: int,
        warmup_dropout: float,
        warmup_lr: float,
        warmup_steps: int,
        warmup_batch_size: int,
        probe_samples: int,
        probe_batch_size: int,
        confidence_lambda: float,
        seed: int,
    ):
        self.model_name = model_name
        self.task_name = task_name
        self.target_modules = list(target_modules)
        self.train_dataset = train_dataset
        self.device = device
        self.local_files_only = local_files_only
        self.warmup_rank = int(warmup_rank)
        self.warmup_alpha = int(warmup_alpha)
        self.warmup_dropout = float(warmup_dropout)
        self.warmup_lr = float(warmup_lr)
        self.warmup_steps = int(warmup_steps)
        self.warmup_batch_size = int(warmup_batch_size)
        self.probe_samples = int(probe_samples)
        self.probe_batch_size = int(probe_batch_size)
        self.confidence_lambda = float(confidence_lambda)
        self.seed = int(seed)
        self.current_attention_mask: Optional[torch.Tensor] = None

    @staticmethod
    def _masked_mean_square(
        tensor: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        values = tensor.detach().float()
        if values.dim() == 3 and attention_mask is not None and attention_mask.shape[:2] == values.shape[:2]:
            weights = attention_mask.detach().to(values.device, dtype=values.dtype).unsqueeze(-1)
            denom = weights.sum().clamp_min(1.0) * values.shape[-1]
            return (values.square() * weights).sum() / denom
        return values.square().mean()

    def _make_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        classifier_params: List[nn.Parameter] = []
        adapter_params: List[nn.Parameter] = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            lowered = name.lower()
            if "classifier" in lowered or ".score" in lowered:
                classifier_params.append(parameter)
            else:
                adapter_params.append(parameter)
        return torch.optim.AdamW(
            [
                {"params": adapter_params, "lr": self.warmup_lr},
                {"params": classifier_params, "lr": self.warmup_lr * 15.0},
            ],
            weight_decay=0.01,
        )

    def _warmup(self, model: nn.Module) -> None:
        if self.warmup_steps <= 0:
            print("[Warm-up] skipped (--warmup_steps <= 0)")
            return

        print("\n" + "=" * 88)
        print("🔥 Phase 0A: Uniform-LoRA Task Warm-up")
        print("=" * 88)
        print(
            f"  uniform_r={self.warmup_rank}, alpha={self.warmup_alpha}, "
            f"dropout={self.warmup_dropout:.2f}, lr={self.warmup_lr:.2e}, "
            f"steps={self.warmup_steps}"
        )

        model.train()
        optimizer = self._make_optimizer(model)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(self.warmup_steps * 0.06)),
            num_training_steps=self.warmup_steps,
        )
        loader = dataset_loader(self.train_dataset, self.warmup_batch_size, shuffle=True)
        iterator = iter(loader)
        losses: List[float] = []

        for step in range(1, self.warmup_steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            inputs = clean_tensor_batch(batch, self.device)
            if "labels" not in inputs:
                raise RuntimeError("Warm-up batch has no labels; check dataset preprocessing.")
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**inputs)
            loss = outputs.loss
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite warm-up loss at step {step}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
            if step == 1 or step % max(25, self.warmup_steps // 4) == 0 or step == self.warmup_steps:
                print(
                    f"  [Warm-up] step {step:>4}/{self.warmup_steps}: "
                    f"loss={np.mean(losses[-min(25, len(losses)):]):.4f}, "
                    f"lr={scheduler.get_last_lr()[0]:.2e}"
                )
        print(f"  [Warm-up] done; mean loss={np.mean(losses):.4f}")

    def _register_fisher_hooks(
        self,
        model: nn.Module,
        module_names: Sequence[str],
    ) -> Tuple[List[Any], Dict[str, List[float]], Dict[str, List[float]], Dict[str, List[float]]]:
        modules_by_name = {
            canonical_module_name(name): module for name, module in model.named_modules()
        }
        missing = [name for name in module_names if name not in modules_by_name]
        if missing:
            raise RuntimeError(f"Fisher hook targets missing from warm-up model: {missing[:5]}")

        fisher_records: Dict[str, List[float]] = defaultdict(list)
        act_records: Dict[str, List[float]] = defaultdict(list)
        grad_records: Dict[str, List[float]] = defaultdict(list)
        hooks: List[Any] = []

        for module_name in module_names:
            module = modules_by_name[module_name]

            def make_hook(key: str):
                def hook_fn(_module: nn.Module, inputs: Tuple[Any, ...], output: Any):
                    if not inputs or not isinstance(inputs[0], torch.Tensor):
                        return
                    x = inputs[0]
                    y = output[0] if isinstance(output, tuple) else output
                    if not isinstance(y, torch.Tensor) or not y.requires_grad:
                        return
                    mask = self.current_attention_mask
                    x_energy = self._masked_mean_square(x, mask)

                    def grad_hook(grad: torch.Tensor, *, captured_x=x_energy, captured_mask=mask):
                        try:
                            g_energy = self._masked_mean_square(grad, captured_mask)
                            fisher_value = (captured_x * g_energy).detach().float().cpu().item()
                            act_value = captured_x.detach().float().cpu().item()
                            grad_value = g_energy.detach().float().cpu().item()
                            if math.isfinite(fisher_value):
                                fisher_records[key].append(float(fisher_value))
                                act_records[key].append(float(act_value))
                                grad_records[key].append(float(grad_value))
                        except Exception:
                            # A single failed hook callback should not poison a full run.
                            pass

                    y.register_hook(grad_hook)

                return hook_fn

            hooks.append(module.register_forward_hook(make_hook(module_name)))

        return hooks, fisher_records, act_records, grad_records

    @staticmethod
    def _robust_scores(lcbs: Mapping[str, float]) -> Dict[str, float]:
        keys = list(lcbs)
        values = np.asarray([lcbs[key] for key in keys], dtype=np.float64)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scale = max(1.4826 * mad, 1e-6)
        z = np.clip((values - median) / scale, -3.0, 3.0)
        # Strictly positive, bounded dynamic range for stable concave allocation.
        positive = np.exp(z)
        return {key: float(score) for key, score in zip(keys, positive)}

    def measure(self) -> Tuple[Dict[str, FisherModuleStats], Dict[str, int], Dict[str, Any]]:
        # Build a temporary uniform adapter only to warm up and collect task-aware scores.
        model = make_peft_model(
            self.model_name,
            self.task_name,
            self.target_modules,
            lora_alpha=self.warmup_alpha,
            lora_dropout=self.warmup_dropout,
            fallback_rank=self.warmup_rank,
            rank_pattern=None,
            local_files_only=self.local_files_only,
        ).to(self.device)

        target_names, module_costs = discover_lora_target_modules(model, self.target_modules)
        print("\n" + "=" * 88)
        print("🔬 Phase 0: Warm-up Fisher Module Importance Measurement")
        print("=" * 88)
        print(f"  Actual target modules : {len(target_names)}")
        print(f"  Target suffixes       : {self.target_modules}")
        print(f"  Probe samples         : {self.probe_samples}")
        print(f"  Confidence lambda     : {self.confidence_lambda:.3f}")
        print(f"  Canonical key sample  : {target_names[:3]}")

        self._warmup(model)

        # Fisher measurement is deterministic with dropout disabled, while gradients stay enabled.
        model.eval()
        hooks, fisher_records, act_records, grad_records = self._register_fisher_hooks(model, target_names)
        n = min(self.probe_samples, len(self.train_dataset))
        probe_dataset = self.train_dataset.select(range(n))
        loader = dataset_loader(probe_dataset, self.probe_batch_size, shuffle=False)

        try:
            for batch_idx, batch in enumerate(loader, start=1):
                inputs = clean_tensor_batch(batch, self.device)
                if "labels" not in inputs:
                    raise RuntimeError("Probe batch has no labels; check dataset preprocessing.")
                self.current_attention_mask = inputs.get("attention_mask")
                model.zero_grad(set_to_none=True)
                outputs = model(**inputs)
                loss = outputs.loss
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite Fisher probe loss at batch {batch_idx}: {loss}")
                loss.backward()
                if batch_idx == 1 or batch_idx % 4 == 0 or batch_idx == len(loader):
                    print(f"  [Probe] batch {batch_idx:>3}/{len(loader)}  loss={float(loss.detach().cpu()):.4f}")
        finally:
            self.current_attention_mask = None
            for hook in hooks:
                hook.remove()

        stats: Dict[str, FisherModuleStats] = {}
        lcb_values: Dict[str, float] = {}
        for name in target_names:
            values = fisher_records.get(name, [])
            if not values:
                raise RuntimeError(
                    f"No Fisher values were recorded for {name}. "
                    "The module hook was not exercised by the model forward path."
                )
            logs = np.log(np.asarray(values, dtype=np.float64) + EPS)
            log_mean = float(logs.mean())
            log_se = float(logs.std(ddof=1) / math.sqrt(len(logs))) if len(logs) > 1 else 0.0
            lcb = log_mean - self.confidence_lambda * log_se
            lcb_values[name] = lcb
            stats[name] = FisherModuleStats(
                module_name=name,
                per_rank_cost=int(module_costs[name]),
                fisher_values=[float(v) for v in values],
                activation_energy_values=[float(v) for v in act_records.get(name, [])],
                gradient_energy_values=[float(v) for v in grad_records.get(name, [])],
                log_fisher_mean=log_mean,
                log_fisher_se=log_se,
                lcb=lcb,
                calibrated_score=0.0,
            )

        calibrated = self._robust_scores(lcb_values)
        for name, score in calibrated.items():
            stats[name].calibrated_score = float(score)

        print("\n  Fisher LCB ranking (highest first):")
        ranked = sorted(stats.values(), key=lambda item: item.calibrated_score, reverse=True)
        for item in ranked:
            print(
                f"    score={item.calibrated_score:7.3f}  "
                f"LCB={item.lcb:9.4f}  SE={item.log_fisher_se:7.4f}  "
                f"n={len(item.fisher_values):2d}  {item.module_name}"
            )

        diagnostic = {
            "warmup_rank": self.warmup_rank,
            "warmup_alpha": self.warmup_alpha,
            "warmup_dropout": self.warmup_dropout,
            "warmup_lr": self.warmup_lr,
            "warmup_steps": self.warmup_steps,
            "probe_samples": n,
            "probe_batch_size": self.probe_batch_size,
            "confidence_lambda": self.confidence_lambda,
            "actual_target_modules": target_names,
            "module_costs": module_costs,
        }

        del model
        safe_empty_cuda_cache()
        return stats, module_costs, diagnostic


# =============================================================================
# Exact parameter-budget allocator
# =============================================================================
@dataclass
class AllocationResult:
    rank_pattern: Dict[str, int]
    budget_requested_params: int
    budget_used_params: int
    budget_unused_params: int
    min_rank: int
    max_rank: int
    utility: float
    per_rank_costs: Dict[str, int]


def exact_budget_rank_allocation(
    module_stats: Mapping[str, FisherModuleStats],
    module_costs: Mapping[str, int],
    budget_params: int,
    min_rank: int,
    max_rank: int,
) -> AllocationResult:
    """
    Allocate integer ranks by dynamic programming under a LoRA-only parameter budget.

    Utility_m(r) = score_m * sqrt(r)

    The square root makes marginal gains diminish as a module receives more rank,
    avoiding the v4.3 failure mode where one high layer absorbs most capacity.
    """
    if min_rank <= 0 or max_rank < min_rank:
        raise ValueError("Require 0 < min_rank <= max_rank.")
    if budget_params <= 0:
        raise ValueError("budget_params must be positive.")

    names = sorted(module_stats)
    if set(names) != set(module_costs):
        raise ValueError("module_stats and module_costs must have identical keys.")

    all_costs = [int(module_costs[name]) for name in names]
    cost_gcd = reduce(gcd, all_costs)
    budget_units = budget_params // cost_gcd
    if budget_units <= 0:
        raise ValueError("Budget is smaller than one rank unit.")

    per_module_choices: List[List[Tuple[int, int, float]]] = []
    for name in names:
        rank_cost_units = int(module_costs[name]) // cost_gcd
        score = max(float(module_stats[name].calibrated_score), 1e-8)
        choices = [
            (rank, rank * rank_cost_units, score * math.sqrt(rank))
            for rank in range(min_rank, max_rank + 1)
        ]
        per_module_choices.append(choices)

    minimum_units = sum(choices[0][1] for choices in per_module_choices)
    if minimum_units > budget_units:
        min_params = minimum_units * cost_gcd
        raise ValueError(
            f"Budget {budget_params:,} cannot fund min_rank={min_rank} for {len(names)} modules; "
            f"needs at least {min_params:,} params."
        )

    # dp[used_units] = (utility, tuple_of_ranks_for_processed_modules)
    dp: Dict[int, Tuple[float, Tuple[int, ...]]] = {0: (0.0, tuple())}
    for name, choices in zip(names, per_module_choices):
        next_dp: Dict[int, Tuple[float, Tuple[int, ...]]] = {}
        for used, (utility, ranks) in dp.items():
            for rank, added_units, added_utility in choices:
                new_used = used + added_units
                if new_used > budget_units:
                    continue
                candidate = (utility + added_utility, ranks + (rank,))
                current = next_dp.get(new_used)
                if current is None or candidate[0] > current[0]:
                    next_dp[new_used] = candidate
        if not next_dp:
            raise RuntimeError(f"Allocator exhausted all feasible states while processing {name}.")
        dp = next_dp

    # Prefer exact budget. If exact is impossible due to heterogeneous dimensions, choose
    # the highest-utility feasible solution and report unused parameters transparently.
    if budget_units in dp:
        used_units = budget_units
    else:
        used_units = max(dp, key=lambda units: (dp[units][0], units))

    utility, ranks = dp[used_units]
    pattern = {name: int(rank) for name, rank in zip(names, ranks)}
    used_params = int(used_units * cost_gcd)
    result = AllocationResult(
        rank_pattern=pattern,
        budget_requested_params=int(budget_params),
        budget_used_params=used_params,
        budget_unused_params=int(budget_params - used_params),
        min_rank=int(min_rank),
        max_rank=int(max_rank),
        utility=float(utility),
        per_rank_costs={name: int(module_costs[name]) for name in names},
    )

    print("\n" + "=" * 88)
    print("🧮 Phase 0B: Exact-Budget Module Rank Allocation")
    print("=" * 88)
    print(f"  Requested LoRA-only budget : {result.budget_requested_params:,}")
    print(f"  Allocated LoRA-only budget : {result.budget_used_params:,}")
    print(f"  Unused budget              : {result.budget_unused_params:,}")
    print(f"  Rank bounds                : [{result.min_rank}, {result.max_rank}]")
    print(f"  Allocation summary         : {summarize_rank_pattern(pattern)}")

    for name in names:
        stat = module_stats[name]
        print(
            f"    r={pattern[name]:2d}  score={stat.calibrated_score:7.3f}  "
            f"LCB={stat.lcb:9.4f}  {name}"
        )
    return result


# =============================================================================
# BO for training hyperparameters only
# =============================================================================
class HyperparamBOSearch:
    def __init__(
        self,
        *,
        model_name: str,
        task_name: str,
        tokenizer: Any,
        train_dataset: Dataset,
        eval_dataset: Dataset,
        device: torch.device,
        local_files_only: bool,
        target_modules: Sequence[str],
        fixed_rank_pattern: Mapping[str, int],
        fallback_rank: int,
        n_trials: int,
        n_startup: int,
        bo_steps: int,
        seed: int,
        label_smoothing: float,
        output_dir: str,
    ):
        self.model_name = model_name
        self.task_name = task_name
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.device = device
        self.local_files_only = local_files_only
        self.target_modules = list(target_modules)
        self.fixed_rank_pattern = dict(fixed_rank_pattern)
        self.fallback_rank = int(fallback_rank)
        self.n_trials = int(n_trials)
        self.n_startup = int(n_startup)
        self.bo_steps = int(bo_steps)
        self.seed = int(seed)
        self.label_smoothing = float(label_smoothing)
        self.output_dir = output_dir
        self.metric_name, self.eval_metric_key = get_metric_names(task_name)
        self.compute_metrics = model_metric_function(task_name)
        self.history: List[Dict[str, Any]] = []

    def _suggest(self, trial: optuna.Trial) -> Dict[str, Any]:
        return {
            "lora_alpha": trial.suggest_int("lora_alpha", 16, 32),
            "learning_rate": trial.suggest_float("learning_rate", 1.5e-5, 6.0e-5, log=True),
            "lora_dropout": trial.suggest_float("lora_dropout", 0.05, 0.20),
        }

    @staticmethod
    def _optimizer(model: nn.Module, learning_rate: float) -> torch.optim.Optimizer:
        classifier_params: List[nn.Parameter] = []
        adapter_params: List[nn.Parameter] = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            lowered = name.lower()
            if "classifier" in lowered or ".score" in lowered:
                classifier_params.append(parameter)
            else:
                adapter_params.append(parameter)
        return torch.optim.AdamW(
            [
                {"params": adapter_params, "lr": learning_rate},
                {"params": classifier_params, "lr": learning_rate * 15.0},
            ],
            weight_decay=0.01,
        )

    def _objective(self, trial: optuna.Trial) -> float:
        config = self._suggest(trial)
        print(
            f"\n🔬 BO Trial {trial.number + 1}/{self.n_trials} | "
            f"alpha={config['lora_alpha']}, lr={config['learning_rate']:.2e}, "
            f"dropout={config['lora_dropout']:.3f}"
        )
        model: Optional[nn.Module] = None
        trainer: Optional[Trainer] = None
        try:
            model = make_peft_model(
                self.model_name,
                self.task_name,
                self.target_modules,
                lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"],
                fallback_rank=self.fallback_rank,
                rank_pattern=self.fixed_rank_pattern,
                local_files_only=self.local_files_only,
            )
            verification = verify_lora_rank_pattern(
                model, self.fixed_rank_pattern, f"BO trial {trial.number + 1}"
            )
            trainable, total = print_param_summary(model, f"BO Trial {trial.number + 1}")
            model.to(self.device)

            trial_dir = os.path.join(self.output_dir, "bo_temp", f"trial_{trial.number + 1}")
            training_args = TrainingArguments(
                output_dir=trial_dir,
                max_steps=self.bo_steps,
                num_train_epochs=1,
                per_device_train_batch_size=16,
                gradient_accumulation_steps=2,
                per_device_eval_batch_size=64,
                learning_rate=config["learning_rate"],
                logging_steps=max(100, self.bo_steps // 4),
                save_strategy="no",
                evaluation_strategy="steps",
                eval_steps=max(100, self.bo_steps // 4),
                report_to="none",
                no_cuda=(self.device.type == "cpu"),
                disable_tqdm=True,
                lr_scheduler_type="cosine",
                warmup_ratio=0.06,
                weight_decay=0.01,
                max_grad_norm=1.0,
                dataloader_num_workers=0,
                label_smoothing_factor=self.label_smoothing,
            )
            optimizer = self._optimizer(model, config["learning_rate"])
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=max(1, int(self.bo_steps * 0.06)),
                num_training_steps=self.bo_steps,
            )
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                tokenizer=self.tokenizer,
                data_collator=default_data_collator,
                compute_metrics=self.compute_metrics,
                optimizers=(optimizer, scheduler),
            )
            trainer.train()
            metrics = trainer.evaluate()
            score = float(metrics.get(self.eval_metric_key, -1.0))
            trial.set_user_attr("lora_only_params", verification["lora_only_params"])
            trial.set_user_attr("trainable_params", trainable)
            trial.set_user_attr("metrics", metrics)
            self.history.append(
                {
                    "trial": trial.number + 1,
                    "score": score,
                    "config": config,
                    "lora_only_params": verification["lora_only_params"],
                    "trainable_params": trainable,
                    "total_params": total,
                    "metrics": metrics,
                }
            )
            print(f"   📊 Trial score={score:.4f} ({self.eval_metric_key})")
            return score
        except Exception as exc:
            print(f"   ❌ Trial failed: {exc}")
            import traceback

            traceback.print_exc()
            self.history.append(
                {"trial": trial.number + 1, "score": -1.0, "config": config, "error": str(exc)}
            )
            return -1.0
        finally:
            del trainer
            del model
            safe_empty_cuda_cache()

    def run(self) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        if self.n_trials <= 0:
            direct = {"lora_alpha": 26, "learning_rate": 4.0e-5, "lora_dropout": 0.10}
            print("[BO] skipped (--n_trials <= 0); using default final hyperparameters:", direct)
            return direct, self.history

        print("\n" + "=" * 88)
        print("🤖 Phase 1: BO over Hyperparameters Only (fixed Fisher rank architecture)")
        print("=" * 88)
        print(f"  Trials: {self.n_trials} (startup={self.n_startup}), max_steps/trial={self.bo_steps}")
        print(f"  Fixed rank pattern: {summarize_rank_pattern(self.fixed_rank_pattern)}")

        sampler = TPESampler(seed=self.seed, n_startup_trials=self.n_startup, multivariate=True)
        pruner = MedianPruner(n_startup_trials=max(2, self.n_startup), n_warmup_steps=2)
        study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
        study.enqueue_trial({"lora_alpha": 26, "learning_rate": 4.0e-5, "lora_dropout": 0.10})
        study.optimize(self._objective, n_trials=self.n_trials, show_progress_bar=False)

        completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
        successful = [trial for trial in completed if trial.value is not None and trial.value > -0.5]
        if not successful:
            raise RuntimeError("All BO trials failed; inspect errors before Phase 2 full training.")
        best = max(successful, key=lambda trial: float(trial.value))
        config = {
            "lora_alpha": int(best.params["lora_alpha"]),
            "learning_rate": float(best.params["learning_rate"]),
            "lora_dropout": float(best.params["lora_dropout"]),
        }
        print(f"\n🏆 BO best score={float(best.value):.4f}, config={config}")
        return config, self.history


# =============================================================================
# Dataset preparation and final training
# =============================================================================
def prepare_datasets(
    model_name: str,
    task_name: str,
    local_files_only: bool,
) -> Tuple[Any, Dataset, Dataset, Dataset, Dataset]:
    if task_name not in TASK_TO_KEYS:
        raise ValueError(f"Unsupported task '{task_name}'. Supported: {sorted(TASK_TO_KEYS)}")

    print("\n📂 Loading dataset...")
    raw = load_dataset("glue", task_name)
    tokenizer = load_tokenizer_with_fallback(model_name, local_files_only=local_files_only)
    s1_key, s2_key = TASK_TO_KEYS[task_name]

    def preprocess(examples: Dict[str, List[Any]]) -> Dict[str, Any]:
        text_pair = (examples[s1_key],) if s2_key is None else (examples[s1_key], examples[s2_key])
        return tokenizer(*text_pair, truncation=True, padding="max_length", max_length=128)

    raw = raw.map(preprocess, batched=True)
    val_key = "validation_matched" if task_name == "mnli" else "validation"
    train_full = raw["train"]
    eval_full = raw[val_key]
    train_search = train_full.select(range(min(30_000, len(train_full))))
    eval_search = eval_full.select(range(min(5_000, len(eval_full))))
    print(f"Train subset: {len(train_search)}, Eval subset: {len(eval_search)}")
    return tokenizer, train_full, eval_full, train_search, eval_search


def make_full_optimizer(model: nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    classifier_params: List[nn.Parameter] = []
    adapter_params: List[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lowered = name.lower()
        if "classifier" in lowered or ".score" in lowered:
            classifier_params.append(parameter)
        else:
            adapter_params.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": learning_rate},
            {"params": classifier_params, "lr": learning_rate * 15.0},
        ],
        weight_decay=0.01,
    )


def run_final_training(
    *,
    model_name: str,
    task_name: str,
    tokenizer: Any,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    device: torch.device,
    local_files_only: bool,
    target_modules: Sequence[str],
    rank_pattern: Mapping[str, int],
    hyperparams: Mapping[str, Any],
    fallback_rank: int,
    output_dir: str,
    full_train_epochs: int,
    label_smoothing: float,
) -> Tuple[Dict[str, Any], Dict[str, Any], int, int]:
    print("\n" + "=" * 88)
    print("🚀 Phase 2: Full Training with Fisher-Allocated Rank Pattern")
    print("=" * 88)
    print(f"  Rank summary : {summarize_rank_pattern(rank_pattern)}")
    print(f"  Hyperparams  : {dict(hyperparams)}")

    model = make_peft_model(
        model_name,
        task_name,
        target_modules,
        lora_alpha=int(hyperparams["lora_alpha"]),
        lora_dropout=float(hyperparams["lora_dropout"]),
        fallback_rank=fallback_rank,
        rank_pattern=rank_pattern,
        local_files_only=local_files_only,
    )
    verification = verify_lora_rank_pattern(model, rank_pattern, "Phase 2 final model")
    trainable_before, total_before = print_param_summary(model, "Full Training (before)")
    model.to(device)

    _, eval_metric_key = get_metric_names(task_name)
    metric_name, _ = get_metric_names(task_name)
    compute_metrics = model_metric_function(task_name)

    train_batch_size = 16
    grad_accum = 2
    # Use the true selected train dataset length rather than a hard-coded original split.
    steps_per_epoch = math.ceil(len(train_dataset) / (train_batch_size * grad_accum))
    total_steps = int(steps_per_epoch * full_train_epochs)
    print(f"  Full training steps: {total_steps} ({full_train_epochs} epochs)")

    # Save/evaluate each epoch and restore the best validation checkpoint for final reporting.
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=full_train_epochs,
        per_device_train_batch_size=train_batch_size,
        gradient_accumulation_steps=grad_accum,
        per_device_eval_batch_size=64,
        learning_rate=float(hyperparams["learning_rate"]),
        logging_steps=200,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=metric_name,
        greater_is_better=True,
        report_to="none",
        no_cuda=(device.type == "cpu"),
        lr_scheduler_type="cosine",
        warmup_ratio=0.06,
        weight_decay=0.01,
        max_grad_norm=1.0,
        dataloader_num_workers=0,
        label_smoothing_factor=label_smoothing,
    )
    optimizer = make_full_optimizer(model, float(hyperparams["learning_rate"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.06)),
        num_training_steps=max(1, total_steps),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, scheduler),
    )
    print("▶️  Starting full training...")
    trainer.train()
    metrics = trainer.evaluate()
    trainable_after, total_after = print_param_summary(model, "Full Training (after)")
    print(f"\n🎯 Final Evaluation: {metrics}")

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    del trainer
    del model
    safe_empty_cuda_cache()
    if total_after != total_before:
        print(f"[Warning] total parameter count changed during training: {total_before} -> {total_after}")
    return metrics, verification, trainable_before, trainable_after


# =============================================================================
# CLI / orchestration
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="v4.4 Warm-up Fisher module rank allocator + reduced BO",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_name", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--task_name", type=str, default="sst2", choices=sorted(TASK_TO_KEYS))
    parser.add_argument("--use_gpu", action="store_true", default=False)
    parser.add_argument("--local_files_only", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./bo_nas_results_v4_4_fisher")

    # Warm-up / Fisher probe.
    parser.add_argument("--warmup_rank", type=int, default=4)
    parser.add_argument("--warmup_alpha", type=int, default=16)
    parser.add_argument("--warmup_dropout", type=float, default=0.05)
    parser.add_argument("--warmup_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--warmup_batch_size", type=int, default=16)
    parser.add_argument("--n_probe_samples", type=int, default=256)
    parser.add_argument("--probe_batch_size", type=int, default=16)
    parser.add_argument("--confidence_lambda", type=float, default=1.0)

    # Exact allocation.
    parser.add_argument(
        "--lora_param_budget",
        type=int,
        default=None,
        help="LoRA-only parameter budget. Default is the task baseline budget (294,912).",
    )
    parser.add_argument("--min_module_rank", type=int, default=2)
    parser.add_argument("--max_module_rank", type=int, default=12)
    parser.add_argument(
        "--allocation_only",
        action="store_true",
        default=False,
        help="Run warm-up + Fisher allocation + final shape verification, then exit without BO/full training.",
    )

    # Reduced BO.
    parser.add_argument("--n_trials", type=int, default=8)
    parser.add_argument("--n_startup", type=int, default=3)
    parser.add_argument("--bo_steps", type=int, default=None)
    parser.add_argument("--bo_train_fraction", type=float, default=1.0)

    # Full train.
    parser.add_argument("--full_train_epochs", type=int, default=None)
    return parser.parse_args()


def json_dump(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")
    target_modules = resolve_target_modules(args.model_name)
    num_layers = get_num_hidden_layers(args.model_name, args.local_files_only)
    label_smoothing = 0.0 if args.task_name in NO_LABEL_SMOOTHING_TASKS else 0.1
    lora_budget = (
        int(args.lora_param_budget)
        if args.lora_param_budget is not None
        else DEFAULT_LORA_PARAM_BUDGET[args.task_name]
    )
    full_epochs = (
        int(args.full_train_epochs)
        if args.full_train_epochs is not None
        else TASK_EPOCHS[args.task_name]
    )
    bo_steps = int(args.bo_steps) if args.bo_steps is not None else TASK_BO_STEPS[args.task_name]

    if not 0.0 < args.bo_train_fraction <= 1.0:
        raise ValueError("--bo_train_fraction must be in (0, 1].")

    print(f"[Device]        {device}")
    print(f"[Model]         {args.model_name}")
    print(f"[Task]          {args.task_name}")
    print(f"[TargetModules] {target_modules}")
    print(f"[NumLayers]     {num_layers}")
    print(f"[LoRA budget]   {lora_budget:,} LoRA-only params")
    print(f"[Label smoothing] {label_smoothing:.1f}")

    tokenizer, train_full, eval_full, train_search, eval_search = prepare_datasets(
        args.model_name, args.task_name, args.local_files_only
    )
    if args.bo_train_fraction < 1.0:
        n = max(1, int(len(train_search) * args.bo_train_fraction))
        train_search = train_search.select(range(n))
        print(f"[BO train fraction] Using first {n}/{len(train_full)} selected training samples.")

    # Phase 0A: warm-up and Fisher measurement.
    measurer = WarmupFisherMeasurer(
        model_name=args.model_name,
        task_name=args.task_name,
        target_modules=target_modules,
        train_dataset=train_search,
        device=device,
        local_files_only=args.local_files_only,
        warmup_rank=args.warmup_rank,
        warmup_alpha=args.warmup_alpha,
        warmup_dropout=args.warmup_dropout,
        warmup_lr=args.warmup_lr,
        warmup_steps=args.warmup_steps,
        warmup_batch_size=args.warmup_batch_size,
        probe_samples=args.n_probe_samples,
        probe_batch_size=args.probe_batch_size,
        confidence_lambda=args.confidence_lambda,
        seed=args.seed,
    )
    module_stats, module_costs, fisher_diagnostic = measurer.measure()
    allocation = exact_budget_rank_allocation(
        module_stats,
        module_costs,
        budget_params=lora_budget,
        min_rank=args.min_module_rank,
        max_rank=args.max_module_rank,
    )

    fisher_json = {
        "task_name": args.task_name,
        "model_name": args.model_name,
        "method": "warmup_fisher_uncertainty_calibrated_module_rank_allocator",
        "args": vars(args),
        "fisher_diagnostic": fisher_diagnostic,
        "module_stats": {name: asdict(stat) for name, stat in module_stats.items()},
        "allocation": asdict(allocation),
    }
    json_dump(output_dir / "fisher_allocation.json", fisher_json)
    print(f"\n💾 Fisher allocation saved to {output_dir / 'fisher_allocation.json'}")

    # Always build a clean final model once and verify that the allocated canonical keys
    # really create the requested A/B shapes before spending BO/full-train compute.
    verification_model = make_peft_model(
        args.model_name,
        args.task_name,
        target_modules,
        lora_alpha=26,
        lora_dropout=0.10,
        fallback_rank=max(allocation.rank_pattern.values()),
        rank_pattern=allocation.rank_pattern,
        local_files_only=args.local_files_only,
    )
    allocation_verification = verify_lora_rank_pattern(
        verification_model, allocation.rank_pattern, "v4.4 allocation smoke check"
    )
    print_param_summary(verification_model, "v4.4 Allocation Smoke Model")
    del verification_model
    safe_empty_cuda_cache()

    if args.allocation_only:
        json_dump(
            output_dir / "allocation_only_results.json",
            {
                "status": "allocation_verified",
                "allocation": asdict(allocation),
                "verification": allocation_verification,
                "args": vars(args),
            },
        )
        print("\n✅ allocation_only completed. No BO or full training was run.")
        return

    # Phase 1: BO searches only training hyperparameters, never rank architecture.
    fallback_rank = int(round(np.mean(list(allocation.rank_pattern.values()))))
    searcher = HyperparamBOSearch(
        model_name=args.model_name,
        task_name=args.task_name,
        tokenizer=tokenizer,
        train_dataset=train_search,
        eval_dataset=eval_search,
        device=device,
        local_files_only=args.local_files_only,
        target_modules=target_modules,
        fixed_rank_pattern=allocation.rank_pattern,
        fallback_rank=fallback_rank,
        n_trials=args.n_trials,
        n_startup=args.n_startup,
        bo_steps=bo_steps,
        seed=args.seed,
        label_smoothing=label_smoothing,
        output_dir=str(output_dir),
    )
    best_hparams, bo_history = searcher.run()
    json_dump(
        output_dir / "bo_search_results.json",
        {
            "method": "fixed_fisher_rank_pattern_hyperparameter_bo",
            "rank_pattern": allocation.rank_pattern,
            "rank_summary": summarize_rank_pattern(allocation.rank_pattern),
            "best_hyperparams": best_hparams,
            "history": bo_history,
            "args": vars(args),
        },
    )
    print(f"💾 BO results saved to {output_dir / 'bo_search_results.json'}")

    # Phase 2: clean full retraining from the base checkpoint.
    final_metrics, final_verification, trainable_before, trainable_after = run_final_training(
        model_name=args.model_name,
        task_name=args.task_name,
        tokenizer=tokenizer,
        train_dataset=train_full,
        eval_dataset=eval_full,
        device=device,
        local_files_only=args.local_files_only,
        target_modules=target_modules,
        rank_pattern=allocation.rank_pattern,
        hyperparams=best_hparams,
        fallback_rank=fallback_rank,
        output_dir=str(output_dir),
        full_train_epochs=full_epochs,
        label_smoothing=label_smoothing,
    )
    _, final_eval_metric_key = get_metric_names(args.task_name)
    final_score = float(final_metrics.get(final_eval_metric_key, final_metrics.get("eval_accuracy", 0.0)))
    reference = TASK_REFERENCE_SCORES.get(args.task_name)

    final_payload = {
        "task_name": args.task_name,
        "model_name": args.model_name,
        "phase3_mode": "LoRA",
        "method": "v4.4_warmup_fisher_uncertainty_calibrated_exact_budget_module_lora",
        "final_eval_results": final_metrics,
        "final_metric_key": final_eval_metric_key,
        "final_score": final_score,
        "best_hyperparams": best_hparams,
        "fisher_allocation": asdict(allocation),
        "phase3_rank_pattern_injected": True,
        "phase3_rank_pattern_summary": summarize_rank_pattern(allocation.rank_pattern),
        "phase3_rank_pattern": allocation.rank_pattern,
        "phase3_rank_verification": final_verification,
        "lora_only_params": int(final_verification["lora_only_params"]),
        "all_trainable_before": int(trainable_before),
        "all_trainable_after": int(trainable_after),
        "reference_score": reference,
        "reference_score_diff": (final_score - reference) if reference is not None else None,
        "args": vars(args),
    }
    json_dump(output_dir / "final_results.json", final_payload)

    print("\n" + "=" * 88)
    print("📊 Final Benchmark Report  [v4.4 Fisher Exact-Budget Module LoRA]")
    print("=" * 88)
    print(f"Final score             : {final_score:.6f} ({final_eval_metric_key})")
    print(f"Rank allocation         : {summarize_rank_pattern(allocation.rank_pattern)}")
    print(f"LoRA-only params        : {final_verification['lora_only_params']:,}")
    print(f"All trainable params    : {trainable_after:,}")
    print(f"Parameter budget used   : {allocation.budget_used_params:,}/{allocation.budget_requested_params:,}")
    print(f"Best hyperparameters    : {best_hparams}")
    if reference is not None:
        print(f"Reference score         : {reference:.6f} (diff {final_score - reference:+.6f})")
    print(f"💾 Final results saved to {output_dir / 'final_results.json'}")
    print("=" * 88)


if __name__ == "__main__":
    main()
