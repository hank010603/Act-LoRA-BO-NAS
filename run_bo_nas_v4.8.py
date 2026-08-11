#!/usr/bin/env python3
"""
Act-LoRA-BO-NAS v4.4/v4.5
Fisher-Guided Budget-and-Allocation BO-NAS

v4.4 main method:
  * BO chooses average rank (therefore total LoRA parameter budget) and training hparams.
  * A task-aware Fisher probe measured once on an inner-train split ranks q/k/v modules.
  * For every BO budget, an exact discrete allocator distributes rank module-wise.
  * BO uses inner-dev only; official GLUE validation is used once after final retraining.

v4.5 extension:
  * Optionally applies layer-group smoothing after Fisher module-wise allocation.
  * Smoothing interpolates raw module ranks with layer-group mean ranks.
  * Budget repair can preserve the original LoRA-only parameter budget after smoothing.
  * This keeps low-rank tasks such as MRPC/QNLI from being forcibly up-ranked.

v4.6 extension (search-procedure upgrades; scoring objective unchanged):
  * (1) Fisher-spread-aware dynamic avg_rank search range.
  * (2) Optional multi-objective BO (accuracy vs. LoRA-only params) with Pareto
        front logging and post-hoc knee-point / budget-constrained selection.
  * (3) Optional Optuna pruning (Median/Hyperband) of unpromising trials mid-training.
  * (5) Optional cross-task warm-start: seeds BO with good configs from other tasks.
  * (6) Optional Fisher-prior-informed sampler that biases early BO exploration
        around the reference budget, scaled by how spread out the Fisher scores are.

v4.7 extension (new allocation-time mechanisms, on top of v4.6):
  * (A) Empirical-Bayes shrinkage of per-module Fisher scores toward the
        global mean, weighted by each module's Fisher estimation uncertainty
        (log_fisher_se). Directly targets small/noisy tasks (CoLA, RTE):
        unreliable module scores get pulled toward "average importance"
        instead of being trusted at face value.
  * (C) Task-difficulty-adaptive utility curvature: the exact allocator's
        per-module utility exponent gamma (score * log1p(rank)**gamma) is
        lowered -- flatter, more egalitarian allocation -- when inner-train
        data is scarce and the raw Fisher-score spread (CV) is high, i.e.
        exactly when the ranking signal is least trustworthy.
  * (B) Redundancy-aware allocation repair: a cheap cosine-similarity
        "fingerprint" between modules' per-probe-batch Fisher values (no
        extra forward/backward passes) approximates functional redundancy.
        A bounded, budget-preserving greedy local search then moves rank
        units away from modules that are heavily "covered" by other
        similar, already high-rank modules, toward modules carrying more
        unique signal. This is a heuristic approximation to a fully
        submodular allocation objective, not an exact solver.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from functools import reduce
from math import gcd
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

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
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
    get_cosine_schedule_with_warmup,
    set_seed,
)

try:
    import optuna
    from optuna.samplers import BaseSampler, TPESampler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError as exc:
    raise SystemExit(f"Optuna is required: {exc}")

try:
    import peft
    from peft import LoraConfig, TaskType, get_peft_model
except ImportError as exc:
    raise SystemExit(f"PEFT is required: {exc}")

EPS = 1e-12
ADAPTER = "default"

TASK_KEYS: Dict[str, Tuple[str, Optional[str]]] = {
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

TASK_EPOCHS = {
    "cola": 20,
    "rte": 20,
    "mrpc": 15,
    "stsb": 10,
    "qnli": 8,
    "sst2": 5,
    "mnli": 5,
    "qqp": 5,
    "wnli": 5,
}

TASK_BO_STEPS = {
    "cola": 1600,
    "rte": 1600,
    "mrpc": 1200,
    "stsb": 1000,
    "qnli": 1000,
    "sst2": 700,
    "mnli": 700,
    "qqp": 700,
    "wnli": 700,
}

NO_SMOOTHING = {"cola", "rte", "mrpc"}

REFERENCE_SCORES = {
    "sst2": 0.960,
    "mnli": 0.899,
    "mrpc": 0.902,
    "qqp": 0.921,
    "qnli": 0.937,
    "rte": 0.875,
    "cola": 0.685,
    "stsb": 0.922,
}


def seed_all(seed: int) -> None:
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def task_metric(task: str) -> Tuple[str, str]:
    if task == "stsb":
        return "pearson", "eval_pearson"
    if task == "cola":
        return "matthews_correlation", "eval_matthews_correlation"
    if task in {"mrpc", "qqp"}:
        return "f1", "eval_f1"
    return "accuracy", "eval_accuracy"


def num_labels(task: str) -> int:
    if task == "stsb":
        return 1
    return 3 if task == "mnli" else 2


def target_suffixes(model_name: str) -> List[str]:
    name = model_name.lower()

    if "deberta-v3" in name or ("deberta" in name and "v3" in name):
        return [
            "query_proj",
            "key_proj",
            "value_proj",
            "pos_query_proj",
        ]

    if "deberta" in name:
        return ["in_proj", "pos_proj", "pos_q_proj"]

    return ["query", "value"]


def canonical(name: str) -> str:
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


def load_tokenizer(model_name: str, local_only: bool):
    for fast in (True, False):
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                use_fast=fast,
                local_files_only=local_only,
            )

            print(f"[Tokenizer] loaded ({'fast' if fast else 'slow'})")
            return tokenizer

        except Exception as exc:
            print(
                f"[Tokenizer warning] "
                f"{'fast' if fast else 'slow'} failed: {exc}"
            )

    raise RuntimeError("Unable to load tokenizer")


def base_model(model_name: str, task: str, local_only: bool) -> nn.Module:
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=num_labels(task),
        finetuning_task=task,
        local_files_only=local_only,
    )

    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=config,
        local_files_only=local_only,
    )


def configure_head(model: nn.Module) -> None:
    for name, parameter in model.named_parameters():
        lowered = name.lower()

        if "classifier" in lowered or ".score" in lowered:
            parameter.requires_grad = True

        if "pooler" in lowered:
            parameter.requires_grad = False


def make_lora(
    model_name: str,
    task: str,
    targets: Sequence[str],
    alpha: int,
    dropout: float,
    fallback_rank: int,
    rank_pattern: Optional[Mapping[str, int]],
    local_only: bool,
) -> nn.Module:
    config_kwargs: Dict[str, Any] = {
        "task_type": TaskType.SEQ_CLS,
        "r": int(fallback_rank),
        "lora_alpha": int(alpha),
        "lora_dropout": float(dropout),
        "target_modules": list(targets),
    }

    if rank_pattern:
        config_kwargs["rank_pattern"] = dict(rank_pattern)

    model = get_peft_model(
        base_model(model_name, task, local_only),
        LoraConfig(**config_kwargs),
    )

    configure_head(model)
    return model


def lora_weights(module: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
        raise AttributeError("No LoRA A/B tensors")

    adapter = ADAPTER

    if adapter not in module.lora_A:
        adapter = next(iter(module.lora_A.keys()))

    return (
        module.lora_A[adapter].weight,
        module.lora_B[adapter].weight,
    )


def discover_modules(
    model: nn.Module,
    targets: Sequence[str],
) -> Tuple[List[str], Dict[str, int]]:
    names: List[str] = []
    costs: Dict[str, int] = {}

    suffixes = tuple(targets)

    for raw_name, module in model.named_modules():
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue

        name = canonical(raw_name)

        if not name.endswith(suffixes):
            continue

        try:
            a_weight, b_weight = lora_weights(module)
        except Exception:
            continue

        names.append(name)
        costs[name] = int(a_weight.shape[1] + b_weight.shape[0])

    names = sorted(set(names))
    costs = {name: costs[name] for name in names}

    if not names:
        raise RuntimeError("No LoRA target modules discovered")

    return names, costs


def rank_summary(pattern: Mapping[str, int]) -> str:
    counts: Dict[int, int] = defaultdict(int)

    for rank in pattern.values():
        counts[int(rank)] += 1

    return ", ".join(
        f"r={rank}: {count} modules"
        for rank, count in sorted(counts.items())
    )


def parse_float_choices(value: str) -> List[float]:
    choices: List[float] = []

    for item in str(value).split(","):
        item = item.strip()

        if not item:
            continue

        choices.append(float(item))

    if not choices:
        raise ValueError("empty smoothing strength choices")

    return sorted(set(choices))


def extract_layer_id(module_name: str) -> Optional[int]:
    match = re.search(r"encoder\.layer\.(\d+)\.", module_name)

    if match is None:
        return None

    return int(match.group(1))


def parse_smoothing_groups(group_string: str) -> List[Tuple[int, int]]:
    groups: List[Tuple[int, int]] = []

    for part in str(group_string).split(","):
        part = part.strip()

        if not part:
            continue

        if "-" in part:
            start, end = part.split("-", 1)
            groups.append((int(start), int(end)))
        else:
            index = int(part)
            groups.append((index, index))

    if not groups:
        raise ValueError("empty smoothing groups")

    return groups


def layer_group_id(
    layer_id: Optional[int],
    groups: Sequence[Tuple[int, int]],
) -> Optional[int]:
    if layer_id is None:
        return None

    for group_index, (start, end) in enumerate(groups):
        if int(start) <= int(layer_id) <= int(end):
            return group_index

    return None


def pattern_lora_params(
    pattern: Mapping[str, int],
    costs: Mapping[str, int],
) -> int:
    return int(
        sum(
            int(costs[name]) * int(rank)
            for name, rank in pattern.items()
        )
    )


def rank_pattern_variance(pattern: Mapping[str, int]) -> float:
    values = np.asarray(
        [float(rank) for rank in pattern.values()],
        dtype=np.float64,
    )

    if values.size == 0:
        return 0.0

    return float(values.var())


def rank_group_summary(
    pattern: Mapping[str, int],
    group_string: str,
) -> Dict[str, Any]:
    groups = parse_smoothing_groups(group_string)
    grouped: Dict[str, List[int]] = defaultdict(list)

    for name, rank in pattern.items():
        layer_id = extract_layer_id(name)
        group_id = layer_group_id(layer_id, groups)

        if group_id is None:
            key = "ungrouped"
        else:
            start, end = groups[group_id]
            key = f"group_{group_id}_layers_{start}_{end}"

        grouped[key].append(int(rank))

    summary: Dict[str, Any] = {}

    for key, values in sorted(grouped.items()):
        array = np.asarray(values, dtype=np.float64)

        summary[key] = {
            "count": int(len(values)),
            "mean_rank": float(array.mean()) if len(values) else 0.0,
            "min_rank": int(array.min()) if len(values) else 0,
            "max_rank": int(array.max()) if len(values) else 0,
            "variance": float(array.var()) if len(values) else 0.0,
        }

    return summary


def repair_rank_pattern_budget(
    pattern: Mapping[str, int],
    costs: Mapping[str, int],
    stats: Mapping[str, FisherStat],
    target_budget: int,
    min_rank: int,
    max_rank: int,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    repaired = {
        name: int(rank)
        for name, rank in pattern.items()
    }

    names = sorted(repaired)

    if not names:
        return repaired, {
            "repaired": False,
            "reason": "empty pattern",
        }

    unit = reduce(
        gcd,
        [
            int(costs[name])
            for name in names
        ],
    )

    target_units = int(target_budget) // int(unit)
    current_units = pattern_lora_params(
        repaired,
        costs,
    ) // int(unit)

    operations: List[Dict[str, Any]] = []

    def score_per_unit(name: str) -> float:
        stat = stats.get(name)

        if stat is None:
            return 0.0

        return float(stat.score) / max(
            float(costs[name]) / float(unit),
            1.0,
        )

    if current_units < target_units:
        needed = target_units - current_units

        while needed > 0:
            updated = False

            candidates = sorted(
                [
                    name
                    for name in names
                    if repaired[name] < int(max_rank)
                ],
                key=lambda name: (
                    score_per_unit(name),
                    -int(costs[name]),
                    name,
                ),
                reverse=True,
            )

            for name in candidates:
                rank_cost = int(costs[name]) // int(unit)

                if rank_cost > needed:
                    continue

                repaired[name] += 1
                needed -= rank_cost
                updated = True

                operations.append(
                    {
                        "module": name,
                        "delta": +1,
                        "remaining_units": int(needed),
                    }
                )

                if needed <= 0:
                    break

            if not updated:
                break

    elif current_units > target_units:
        excess = current_units - target_units

        while excess > 0:
            updated = False

            candidates = sorted(
                [
                    name
                    for name in names
                    if repaired[name] > int(min_rank)
                ],
                key=lambda name: (
                    score_per_unit(name),
                    int(costs[name]),
                    name,
                ),
            )

            for name in candidates:
                rank_cost = int(costs[name]) // int(unit)

                if rank_cost > excess:
                    continue

                repaired[name] -= 1
                excess -= rank_cost
                updated = True

                operations.append(
                    {
                        "module": name,
                        "delta": -1,
                        "remaining_units": int(excess),
                    }
                )

                if excess <= 0:
                    break

            if not updated:
                break

    final_budget = pattern_lora_params(
        repaired,
        costs,
    )

    return repaired, {
        "repaired": final_budget != pattern_lora_params(pattern, costs),
        "target_budget": int(target_budget),
        "initial_budget": int(pattern_lora_params(pattern, costs)),
        "final_budget": int(final_budget),
        "budget_gap": int(final_budget - int(target_budget)),
        "num_operations": len(operations),
        "operations_preview": operations[:20],
    }


def smooth_rank_pattern_by_layer_group(
    pattern: Mapping[str, int],
    costs: Mapping[str, int],
    stats: Mapping[str, FisherStat],
    smoothing_strength: float,
    smoothing_groups: str,
    min_rank: int,
    max_rank: int,
    target_budget: Optional[int] = None,
    preserve_budget: bool = True,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    beta = min(
        max(
            float(smoothing_strength),
            0.0,
        ),
        1.0,
    )

    raw_pattern = {
        name: int(rank)
        for name, rank in pattern.items()
    }

    raw_budget = pattern_lora_params(
        raw_pattern,
        costs,
    )

    raw_variance = rank_pattern_variance(raw_pattern)

    if beta <= 0.0:
        return raw_pattern, {
            "enabled": True,
            "applied": False,
            "reason": "smoothing_strength <= 0",
            "smoothing_strength": float(beta),
            "raw_rank_summary": rank_summary(raw_pattern),
            "smoothed_rank_summary": rank_summary(raw_pattern),
            "raw_rank_variance": raw_variance,
            "smoothed_rank_variance": raw_variance,
            "raw_lora_only_params": int(raw_budget),
            "smoothed_lora_only_params": int(raw_budget),
            "budget_repair": None,
        }

    groups = parse_smoothing_groups(smoothing_groups)

    module_to_group: Dict[str, int] = {}
    group_values: Dict[int, List[int]] = defaultdict(list)

    for name, rank in raw_pattern.items():
        group_id = layer_group_id(
            extract_layer_id(name),
            groups,
        )

        if group_id is None:
            continue

        module_to_group[name] = group_id
        group_values[group_id].append(int(rank))

    group_means = {
        group_id: float(np.mean(values))
        for group_id, values in group_values.items()
        if values
    }

    smoothed: Dict[str, int] = {}

    for name, rank in raw_pattern.items():
        raw_rank = float(rank)

        if name not in module_to_group:
            new_rank = int(round(raw_rank))
        else:
            mean_rank = group_means[module_to_group[name]]
            interpolated = (
                (1.0 - beta) * raw_rank
                + beta * mean_rank
            )
            new_rank = int(round(interpolated))

        new_rank = max(
            int(min_rank),
            min(
                int(max_rank),
                new_rank,
            ),
        )

        smoothed[name] = new_rank

    budget_before_repair = pattern_lora_params(
        smoothed,
        costs,
    )

    repair_info: Optional[Dict[str, Any]] = None

    if preserve_budget:
        smoothed, repair_info = repair_rank_pattern_budget(
            smoothed,
            costs,
            stats,
            int(target_budget or raw_budget),
            int(min_rank),
            int(max_rank),
        )

    final_budget = pattern_lora_params(
        smoothed,
        costs,
    )

    return smoothed, {
        "enabled": True,
        "applied": True,
        "smoothing_strength": float(beta),
        "smoothing_groups": str(smoothing_groups),
        "raw_rank_summary": rank_summary(raw_pattern),
        "smoothed_rank_summary": rank_summary(smoothed),
        "raw_rank_variance": raw_variance,
        "smoothed_rank_variance": rank_pattern_variance(smoothed),
        "raw_group_summary": rank_group_summary(raw_pattern, smoothing_groups),
        "smoothed_group_summary": rank_group_summary(smoothed, smoothing_groups),
        "raw_lora_only_params": int(raw_budget),
        "budget_before_repair": int(budget_before_repair),
        "smoothed_lora_only_params": int(final_budget),
        "target_lora_only_params": int(target_budget or raw_budget),
        "budget_repair": repair_info,
    }


def apply_optional_group_smoothing(
    args: argparse.Namespace,
    allocation: Allocation,
    costs: Mapping[str, int],
    stats: Mapping[str, FisherStat],
    smoothing_strength: float,
) -> Tuple[Allocation, Dict[str, Any]]:
    raw_pattern = dict(allocation.rank_pattern)
    raw_variance = rank_pattern_variance(raw_pattern)

    info: Dict[str, Any] = {
        "method_version": getattr(args, "method_version", "v4.4"),
        "enabled": bool(getattr(args, "enable_group_smoothing", False)),
        "applied": False,
        "smoothing_strength": float(smoothing_strength),
        "smoothing_groups": getattr(args, "smoothing_groups", "0-3,4-7,8-11"),
        "trigger_variance": float(
            getattr(args, "smoothing_trigger_variance", -1.0)
        ),
        "raw_rank_summary": rank_summary(raw_pattern),
        "smoothed_rank_summary": rank_summary(raw_pattern),
        "raw_rank_variance": raw_variance,
        "smoothed_rank_variance": raw_variance,
        "raw_lora_only_params": pattern_lora_params(raw_pattern, costs),
        "smoothed_lora_only_params": pattern_lora_params(raw_pattern, costs),
        "reason": "disabled",
    }

    if (
        getattr(args, "method_version", "v4.4") != "v4.5"
        or not getattr(args, "enable_group_smoothing", False)
    ):
        return allocation, info

    if smoothing_strength <= 0.0:
        info["reason"] = "smoothing_strength <= 0"
        return allocation, info

    trigger = float(
        getattr(args, "smoothing_trigger_variance", -1.0)
    )

    if trigger >= 0.0 and raw_variance < trigger:
        info["reason"] = (
            f"raw rank variance {raw_variance:.6f} "
            f"< trigger {trigger:.6f}"
        )
        return allocation, info

    smoothed_pattern, smoothing_info = smooth_rank_pattern_by_layer_group(
        raw_pattern,
        costs,
        stats,
        smoothing_strength=smoothing_strength,
        smoothing_groups=getattr(args, "smoothing_groups", "0-3,4-7,8-11"),
        min_rank=int(args.min_module_rank),
        max_rank=int(args.max_module_rank),
        target_budget=int(allocation.budget_used_params),
        preserve_budget=not bool(
            getattr(args, "disable_smoothing_budget_repair", False)
        ),
    )

    used_budget = pattern_lora_params(
        smoothed_pattern,
        costs,
    )

    smoothed_allocation = Allocation(
        rank_pattern=smoothed_pattern,
        budget_requested_params=int(allocation.budget_requested_params),
        budget_used_params=int(used_budget),
        budget_unused_params=int(
            allocation.budget_requested_params - used_budget
        ),
        min_rank=int(allocation.min_rank),
        max_rank=int(allocation.max_rank),
        utility=float(allocation.utility),
    )

    smoothing_info.update(
        {
            "method_version": "v4.5",
            "reason": "applied",
        }
    )

    return smoothed_allocation, smoothing_info


def verify_pattern(
    model: nn.Module,
    pattern: Mapping[str, int],
    label: str,
) -> Dict[str, Any]:
    planned = {
        canonical(name): int(rank)
        for name, rank in pattern.items()
    }

    actual: Dict[str, int] = {}
    lora_params = 0
    errors: List[str] = []

    for raw_name, module in model.named_modules():
        name = canonical(raw_name)

        if name not in planned:
            continue

        try:
            a_weight, b_weight = lora_weights(module)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            continue

        a_rank = int(a_weight.shape[0])
        b_rank = int(b_weight.shape[1])

        if a_rank != b_rank or a_rank != planned[name]:
            errors.append(
                f"{name}: expected r={planned[name]}, "
                f"actual A/B={a_rank}/{b_rank}"
            )

        actual[name] = a_rank
        lora_params += int(a_weight.numel() + b_weight.numel())

    missing = sorted(set(planned) - set(actual))
    errors.extend(f"missing module: {name}" for name in missing)

    if errors:
        raise RuntimeError(
            f"[{label}] rank verification failed:\n  - "
            + "\n  - ".join(errors)
        )

    payload = {
        "num_modules": len(actual),
        "rank_pattern": actual,
        "rank_summary": rank_summary(actual),
        "lora_only_params": lora_params,
    }

    print(
        f"   [Rank Verify] ✅ {label}: "
        f"{payload['num_modules']} modules, "
        f"{payload['rank_summary']}, "
        f"LoRA-only={lora_params:,}"
    )

    return payload


def param_summary(model: nn.Module, label: str) -> Tuple[int, int]:
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
    else:
        trainable = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        total = sum(parameter.numel() for parameter in model.parameters())

    print(
        f"📐 [{label}] "
        f"trainable={trainable:,} "
        f"({100 * trainable / total:.4f}%), "
        f"total={total:,}"
    )

    return int(trainable), int(total)


def tensor_batch(
    batch: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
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
        if key in allowed and isinstance(value, torch.Tensor):
            out["labels" if key == "label" else key] = value.to(device)

    return out


def loader(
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


def metric_fn(task: str):
    metric = evaluate.load("glue", task)
    regression = task == "stsb"

    def compute(prediction: EvalPrediction) -> Dict[str, float]:
        logits = prediction.predictions

        if regression:
            values = np.squeeze(logits)
        else:
            values = np.argmax(logits, axis=1)

        return metric.compute(
            predictions=values,
            references=prediction.label_ids,
        )

    return compute


def make_optimizer(
    model: nn.Module,
    learning_rate: float,
) -> torch.optim.Optimizer:
    adapter_parameters = []
    head_parameters = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        lowered = name.lower()

        if "classifier" in lowered or ".score" in lowered:
            head_parameters.append(parameter)
        else:
            adapter_parameters.append(parameter)

    return torch.optim.AdamW(
        [
            {
                "params": adapter_parameters,
                "lr": learning_rate,
            },
            {
                "params": head_parameters,
                "lr": learning_rate * 15.0,
            },
        ],
        weight_decay=0.01,
    )


@dataclass
class FisherStat:
    module_name: str
    per_rank_cost: int
    fisher_values: List[float]
    log_fisher_mean: float
    log_fisher_se: float
    lcb: float
    score: float
    # v4.7 (A): pre-shrinkage score, kept for diagnostics. Equal to `score`
    # unless empirical-Bayes shrinkage is enabled, in which case `score` is
    # overwritten with the shrunk value and this preserves the original.
    raw_score: Optional[float] = None


class FisherMeasurer:
    def __init__(
        self,
        args: argparse.Namespace,
        train: Dataset,
        device: torch.device,
        targets: Sequence[str],
    ):
        self.args = args
        self.train = train
        self.device = device
        self.targets = list(targets)

        self.mask: Optional[torch.Tensor] = None
        self.calls: Dict[str, List[float]] = defaultdict(list)

    @staticmethod
    def masked_ms(
        tensor: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        values = tensor.detach().float()

        if (
            values.dim() == 3
            and mask is not None
            and mask.shape[:2] == values.shape[:2]
        ):
            weights = mask.detach().to(
                values.device,
                dtype=values.dtype,
            ).unsqueeze(-1)

            denominator = (
                weights.sum().clamp_min(1.0)
                * values.shape[-1]
            )

            return (values.square() * weights).sum() / denominator

        return values.square().mean()

    def warmup(self, model: nn.Module) -> None:
        steps = int(self.args.warmup_steps)

        if steps <= 0:
            print("[Warm-up] skipped")
            return

        print(
            f"\n🔥 Fisher warm-up: "
            f"r={self.args.warmup_rank}, "
            f"steps={steps}, "
            f"lr={self.args.warmup_lr:.2e}"
        )

        model.train()

        optimizer = make_optimizer(
            model,
            float(self.args.warmup_lr),
        )

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            max(1, int(steps * 0.06)),
            steps,
        )

        iterator = iter(
            loader(
                self.train,
                self.args.warmup_batch_size,
                True,
            )
        )

        losses: List[float] = []

        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(
                    loader(
                        self.train,
                        self.args.warmup_batch_size,
                        True,
                    )
                )
                batch = next(iterator)

            inputs = tensor_batch(batch, self.device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(**inputs)

            if outputs.loss is None or not torch.isfinite(outputs.loss):
                raise RuntimeError(
                    f"non-finite warm-up loss: {outputs.loss}"
                )

            outputs.loss.backward()

            torch.nn.utils.clip_grad_norm_(
                [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
                1.0,
            )

            optimizer.step()
            scheduler.step()

            losses.append(float(outputs.loss.detach().cpu()))

            if (
                step == 1
                or step % max(25, steps // 4) == 0
                or step == steps
            ):
                print(
                    f"  [Warm-up] {step:4d}/{steps}: "
                    f"loss={np.mean(losses[-min(25, len(losses)):]):.4f}"
                )

        print(f"  [Warm-up] mean loss={np.mean(losses):.4f}")

    @staticmethod
    def family(name: str) -> str:
        for suffix in (
            "query_proj",
            "key_proj",
            "value_proj",
            "pos_query_proj",
        ):
            if name.endswith(suffix):
                return suffix

        return name.rsplit(".", 1)[-1]

    @staticmethod
    def compute_redundancy_matrix(
        records: Mapping[str, List[float]],
    ) -> Dict[str, Dict[str, float]]:
        names = sorted(records)
        arrays = {
            name: np.asarray(records[name], dtype=np.float64)
            for name in names
        }

        matrix: Dict[str, Dict[str, float]] = {name: {} for name in names}

        for i, a in enumerate(names):
            for b in names[i + 1:]:
                array_a, array_b = arrays[a], arrays[b]

                if (
                    len(array_a) < 2
                    or array_a.std() < 1e-12
                    or array_b.std() < 1e-12
                ):
                    corr = 0.0
                else:
                    raw_corr = float(
                        np.corrcoef(array_a, array_b)[0, 1]
                    )
                    corr = raw_corr if math.isfinite(raw_corr) else 0.0

                # Only positive correlation counts as redundancy: modules
                # that spike together on the same examples are duplicating
                # signal. Negative/zero correlation means they react to
                # different examples, i.e. they are complementary, so it
                # is left at 0 rather than treated as "anti-redundant".
                redundancy_value = max(0.0, corr)

                matrix[a][b] = redundancy_value
                matrix[b][a] = redundancy_value

        return matrix

    @classmethod
    def balanced_scores(
        cls,
        lcbs: Mapping[str, float],
    ) -> Dict[str, float]:
        groups: Dict[str, List[str]] = defaultdict(list)

        for name in lcbs:
            groups[cls.family(name)].append(name)

        values = np.array(
            list(lcbs.values()),
            dtype=np.float64,
        )

        median = float(np.median(values))

        scale = max(
            1.4826
            * float(np.median(np.abs(values - median))),
            1e-6,
        )

        scores: Dict[str, float] = {}

        for names in groups.values():
            ordered = sorted(
                names,
                key=lambda name: (lcbs[name], name),
            )

            for index, name in enumerate(ordered):
                family_score = 0.75 + (index + 0.5) / len(ordered)

                correction = math.exp(
                    0.10
                    * math.tanh(
                        (lcbs[name] - median) / scale
                    )
                )

                scores[name] = float(
                    family_score * correction
                )

        return scores

    def measure(
        self,
    ) -> Tuple[
        Dict[str, FisherStat],
        Dict[str, int],
        Dict[str, Any],
    ]:
        args = self.args

        model = make_lora(
            args.model_name,
            args.task_name,
            self.targets,
            args.warmup_alpha,
            args.warmup_dropout,
            args.warmup_rank,
            None,
            args.local_files_only,
        ).to(self.device)

        names, costs = discover_modules(
            model,
            self.targets,
        )

        print(
            f"\n🔬 Phase 0 Fisher: "
            f"modules={len(names)}, "
            f"probe_samples={args.n_probe_samples}, "
            f"inner-train only"
        )

        self.warmup(model)

        modules_by_name = {
            canonical(name): module
            for name, module in model.named_modules()
        }

        hooks = []
        self.calls = defaultdict(list)

        for name in names:
            module = modules_by_name[name]

            def make_hook(key: str):
                def hook(
                    _module: nn.Module,
                    inputs: Tuple[Any, ...],
                    output: Any,
                ):
                    if (
                        not inputs
                        or not isinstance(inputs[0], torch.Tensor)
                    ):
                        return

                    y = (
                        output[0]
                        if isinstance(output, tuple)
                        else output
                    )

                    if (
                        not isinstance(y, torch.Tensor)
                        or not y.requires_grad
                    ):
                        return

                    x_energy = self.masked_ms(
                        inputs[0],
                        self.mask,
                    )

                    def grad_hook(
                        gradient: torch.Tensor,
                        x_energy=x_energy,
                        key=key,
                    ):
                        value = float(
                            (
                                x_energy
                                * self.masked_ms(
                                    gradient,
                                    self.mask,
                                )
                            )
                            .detach()
                            .cpu()
                        )

                        if math.isfinite(value):
                            self.calls[key].append(value)

                    y.register_hook(grad_hook)

                return hook

            hooks.append(
                module.register_forward_hook(
                    make_hook(name)
                )
            )

        records: Dict[str, List[float]] = defaultdict(list)

        probe = self.train.select(
            range(
                min(
                    int(args.n_probe_samples),
                    len(self.train),
                )
            )
        )

        try:
            for batch_index, batch in enumerate(
                loader(
                    probe,
                    args.probe_batch_size,
                    False,
                ),
                1,
            ):
                inputs = tensor_batch(batch, self.device)

                self.mask = inputs.get("attention_mask")
                self.calls = defaultdict(list)

                model.zero_grad(set_to_none=True)

                outputs = model(**inputs)

                if (
                    outputs.loss is None
                    or not torch.isfinite(outputs.loss)
                ):
                    raise RuntimeError(
                        f"non-finite probe loss: {outputs.loss}"
                    )

                outputs.loss.backward()

                for name in names:
                    values = self.calls.get(name, [])

                    if not values:
                        raise RuntimeError(
                            f"No Fisher callback for "
                            f"{name} in probe batch {batch_index}"
                        )

                    records[name].append(
                        float(np.mean(values))
                    )

                if batch_index == 1 or batch_index % 4 == 0:
                    print(
                        f"  [Probe] batch {batch_index}: "
                        f"loss={float(outputs.loss.detach().cpu()):.4f}"
                    )

        finally:
            self.mask = None

            for hook in hooks:
                hook.remove()

        lcbs: Dict[str, float] = {}
        temporary: Dict[str, Dict[str, Any]] = {}

        for name in names:
            values = records[name]

            logs = np.log(
                np.asarray(values, dtype=np.float64)
                + EPS
            )

            mean = float(logs.mean())

            if len(logs) > 1:
                standard_error = float(
                    logs.std(ddof=1)
                    / math.sqrt(len(logs))
                )
            else:
                standard_error = 0.0

            lcb = mean - float(args.confidence_lambda) * standard_error

            lcbs[name] = lcb

            temporary[name] = {
                "values": values,
                "mean": mean,
                "se": standard_error,
                "lcb": lcb,
            }

        scores = self.balanced_scores(lcbs)

        stats = {
            name: FisherStat(
                module_name=name,
                per_rank_cost=costs[name],
                fisher_values=temporary[name]["values"],
                log_fisher_mean=temporary[name]["mean"],
                log_fisher_se=temporary[name]["se"],
                lcb=temporary[name]["lcb"],
                score=scores[name],
                raw_score=scores[name],
            )
            for name in names
        }

        # v4.7 (B): pairwise module redundancy, computed for free from the
        # per-batch Fisher magnitude series already collected above (no
        # extra forward/backward passes). Two modules are "redundant" if
        # their Fisher signal rises and falls together across the same
        # probe batches -- i.e. they are sensitive to the same examples --
        # as opposed to firing on different examples (complementary).
        redundancy = self.compute_redundancy_matrix(records)

        print("  Fisher utility ranking:")

        for stat in sorted(
            stats.values(),
            key=lambda item: item.score,
            reverse=True,
        ):
            print(
                f"    score={stat.score:.3f} "
                f"LCB={stat.lcb:.4f} "
                f"{stat.module_name}"
            )

        diagnostic = {
            "actual_target_modules": names,
            "module_costs": costs,
            "warmup_steps": args.warmup_steps,
            "probe_samples": len(probe),
            "confidence_lambda": args.confidence_lambda,
            "module_redundancy": redundancy,
        }

        del model
        clear_memory()

        return stats, costs, diagnostic


# ---------------------------------------------------------------------------
# v4.7 (A): Empirical-Bayes shrinkage of Fisher scores
# ---------------------------------------------------------------------------

def shrink_fisher_scores(
    stats: Mapping[str, FisherStat],
    enable: bool,
    tau: Optional[float] = None,
) -> Tuple[Dict[str, FisherStat], Dict[str, Any]]:
    """Shrink each module's Fisher score toward the grand mean, proportional
    to how uncertain that module's own estimate is (its log-Fisher standard
    error). This is a James-Stein / empirical-Bayes style shrinkage:

        w_i          = 1 / (1 + (se_i / tau)^2)
        score_shrunk = w_i * score_i + (1 - w_i) * mean(score)

    Modules with a small, reliable standard error keep close to their raw
    score (w_i near 1). Modules whose Fisher estimate is noisy -- which is
    exactly what happens on small inner-train splits like CoLA/RTE/MRPC --
    get pulled toward the average-importance prior instead of being taken
    at face value. This directly targets the failure mode where a noisy
    Fisher probe on a small dataset over- or under-allocates rank to a
    module based on what is really just estimation noise, rather than a
    stable signal.

    `tau` defaults to the median of all modules' log-Fisher standard errors
    when not given, so the shrinkage strength self-calibrates to how noisy
    this particular task's probe was.
    """
    names = sorted(stats)

    info: Dict[str, Any] = {
        "enabled": bool(enable),
        "applied": False,
    }

    if not enable or not names:
        info["reason"] = "disabled" if not enable else "no modules"
        return dict(stats), info

    raw_scores = np.asarray(
        [float(stats[name].score) for name in names],
        dtype=np.float64,
    )
    standard_errors = np.asarray(
        [float(stats[name].log_fisher_se) for name in names],
        dtype=np.float64,
    )

    grand_mean = float(raw_scores.mean())

    if tau is None:
        nonzero_se = standard_errors[standard_errors > 1e-12]
        tau_value = float(np.median(nonzero_se)) if nonzero_se.size else 1e-6
        tau_value = max(tau_value, 1e-6)
        tau_source = "auto_median_se"
    else:
        tau_value = max(float(tau), 1e-6)
        tau_source = "user_specified"

    shrunk: Dict[str, FisherStat] = {}
    weights: Dict[str, float] = {}

    for name in names:
        stat = stats[name]
        se = float(stat.log_fisher_se)

        weight = 1.0 / (1.0 + (se / tau_value) ** 2)
        shrunk_score = weight * float(stat.score) + (1.0 - weight) * grand_mean

        weights[name] = float(weight)

        shrunk[name] = FisherStat(
            module_name=stat.module_name,
            per_rank_cost=stat.per_rank_cost,
            fisher_values=stat.fisher_values,
            log_fisher_mean=stat.log_fisher_mean,
            log_fisher_se=stat.log_fisher_se,
            lcb=stat.lcb,
            score=float(shrunk_score),
            raw_score=float(stat.score),
        )

    info.update(
        {
            "applied": True,
            "tau": tau_value,
            "tau_source": tau_source,
            "grand_mean_score": grand_mean,
            "per_module_weight": weights,
            "raw_score_summary": {
                name: float(stats[name].score) for name in names
            },
            "shrunk_score_summary": {
                name: float(shrunk[name].score) for name in names
            },
        }
    )

    print(
        f"\n🧲 [Score shrinkage] tau={tau_value:.4f} ({tau_source}), "
        f"grand_mean={grand_mean:.3f}; weights range="
        f"[{min(weights.values()):.3f}, {max(weights.values()):.3f}]"
    )

    return shrunk, info


# ---------------------------------------------------------------------------
# v4.6 (1): Fisher-spread-aware dynamic avg_rank search range
# ---------------------------------------------------------------------------

def compute_fisher_spread(stats: Mapping[str, FisherStat]) -> Dict[str, float]:
    """Summarize how spread out / concentrated the Fisher utility scores are.

    A low coefficient of variation (cv) means modules are roughly equally
    important, so the *choice* of average rank matters less (the allocator
    will end up close to uniform regardless) -> narrow the avg_rank search.
    A high cv means some modules are much more important than others, so the
    total-budget choice interacts more strongly with the allocation -> widen
    the avg_rank search so BO can find the right operating point.
    """
    scores = np.asarray(
        [float(stat.score) for stat in stats.values()],
        dtype=np.float64,
    )

    if scores.size == 0:
        return {"mean": 0.0, "std": 0.0, "cv": 0.0, "num_modules": 0}

    mean = float(scores.mean())
    std = float(scores.std())
    cv = std / max(mean, 1e-8)

    return {
        "mean": mean,
        "std": std,
        "cv": cv,
        "num_modules": int(scores.size),
    }


def adjust_avg_rank_range(
    args: argparse.Namespace,
    stats: Mapping[str, FisherStat],
) -> Tuple[int, int, Dict[str, Any]]:
    """Return a (possibly widened/narrowed) [min_avg_rank, max_avg_rank] range.

    The user-specified --min_avg_rank/--max_avg_rank are treated as the
    baseline width; this function only rescales that width around
    --reference_avg_rank based on the Fisher-score coefficient of variation,
    and always clamps back into [min_module_rank, max_module_rank] and into
    the user's original hard bounds is NOT enforced (the point is to let the
    range move), but module-rank feasibility bounds always are.
    """
    spread = compute_fisher_spread(stats)

    info: Dict[str, Any] = {
        "enabled": bool(getattr(args, "enable_dynamic_range", False)),
        "fisher_spread": spread,
        "original_min_avg_rank": int(args.min_avg_rank),
        "original_max_avg_rank": int(args.max_avg_rank),
    }

    if not getattr(args, "enable_dynamic_range", False):
        info["adjusted"] = False
        info["reason"] = "disabled"
        return int(args.min_avg_rank), int(args.max_avg_rank), info

    cv = spread["cv"]
    reference_cv = 0.30  # empirical "typical spread" anchor
    sensitivity = float(getattr(args, "dynamic_range_sensitivity", 1.0))

    # scale in [0.4, 2.0] so the range can shrink to 40% or grow to 200%
    raw_scale = (cv / reference_cv) * sensitivity
    scale = float(max(0.4, min(2.0, raw_scale)))

    base_half_width = (
        float(args.max_avg_rank) - float(args.min_avg_rank)
    ) / 2.0
    center = float(args.reference_avg_rank)
    new_half_width = max(1.0, base_half_width * scale)

    new_min = int(round(center - new_half_width))
    new_max = int(round(center + new_half_width))

    new_min = max(int(args.min_module_rank), new_min)
    new_max = min(int(args.max_module_rank), new_max)

    if new_max <= new_min:
        new_max = new_min + 1

    info.update(
        {
            "adjusted": True,
            "reason": "cv-scaled range",
            "coefficient_of_variation": cv,
            "reference_cv": reference_cv,
            "sensitivity": sensitivity,
            "scale_applied": scale,
            "adjusted_min_avg_rank": new_min,
            "adjusted_max_avg_rank": new_max,
        }
    )

    print(
        f"\n📏 [Dynamic range] Fisher-score CV={cv:.4f} "
        f"(mean={spread['mean']:.3f}, std={spread['std']:.3f}) "
        f"-> scale={scale:.3f} -> avg_rank range "
        f"[{args.min_avg_rank},{args.max_avg_rank}] -> [{new_min},{new_max}]"
    )

    return new_min, new_max, info


# ---------------------------------------------------------------------------
# v4.7 (C): task-difficulty-adaptive utility curvature
# ---------------------------------------------------------------------------

def compute_utility_gamma(
    cv: float,
    data_size: int,
    args: argparse.Namespace,
) -> Tuple[float, Dict[str, Any]]:
    """Decide how fast the allocator's assumed marginal utility of rank
    should saturate, based on the same Fisher-CV signal used for (1) and on
    how much inner-train data this task actually has.

    The allocator's utility-per-rank term is `score * log1p(rank) ** gamma`.
    `gamma = 1.0` reproduces the original v4.4/v4.5/v4.6 behaviour exactly.

    Intuition: a high Fisher-score CV combined with a small inner-train
    split (CoLA/RTE/MRPC-like tasks) means a *few* modules look important,
    but that "look important" signal comes from very few examples and is
    therefore more likely to be noise than for a large task like MNLI/QQP.
    In that regime we want the allocator to be more conservative about
    pushing a lot of rank onto a small number of modules -- i.e. faster
    saturating (smaller gamma) -- rather than fully trusting the ranking
    and stacking rank onto whatever looks best. Large, low-CV tasks keep
    gamma close to 1 (near the original, more "trusting" behaviour).
    """
    info: Dict[str, Any] = {
        "enabled": bool(getattr(args, "enable_adaptive_curvature", False)),
    }

    if not getattr(args, "enable_adaptive_curvature", False):
        info["applied"] = False
        info["gamma"] = 1.0
        return 1.0, info

    reference_cv = 0.30
    reference_data_size = float(getattr(args, "reference_data_size", 20000))
    kappa_cv = float(getattr(args, "curvature_kappa_cv", 1.0))
    kappa_data = float(getattr(args, "curvature_kappa_data", 1.0))
    gamma_min = float(getattr(args, "gamma_min", 0.3))
    gamma_max = float(getattr(args, "gamma_max", 1.0))

    cv_penalty = max(0.0, (cv / reference_cv) - 1.0) * kappa_cv
    data_penalty = (
        max(0.0, (reference_data_size / max(float(data_size), 1.0)) - 1.0)
        * kappa_data
    )

    raw_gamma = 1.0 / (1.0 + cv_penalty + data_penalty)
    gamma = float(max(gamma_min, min(gamma_max, raw_gamma)))

    info.update(
        {
            "applied": True,
            "coefficient_of_variation": float(cv),
            "reference_cv": reference_cv,
            "data_size": int(data_size),
            "reference_data_size": reference_data_size,
            "cv_penalty": float(cv_penalty),
            "data_penalty": float(data_penalty),
            "raw_gamma": float(raw_gamma),
            "gamma": gamma,
            "gamma_min": gamma_min,
            "gamma_max": gamma_max,
        }
    )

    print(
        f"\n📐 [Adaptive curvature] cv={cv:.4f}, data_size={data_size} "
        f"-> cv_penalty={cv_penalty:.3f}, data_penalty={data_penalty:.3f} "
        f"-> gamma={gamma:.3f} (1.0 = original log1p(rank) shape)"
    )

    return gamma, info


@dataclass
class Allocation:
    rank_pattern: Dict[str, int]
    budget_requested_params: int
    budget_used_params: int
    budget_unused_params: int
    min_rank: int
    max_rank: int
    utility: float


def budget_from_avg(
    costs: Mapping[str, int],
    average_rank: int,
) -> int:
    return int(
        sum(
            int(cost) * int(average_rank)
            for cost in costs.values()
        )
    )


def allocate_exact(
    stats: Mapping[str, FisherStat],
    costs: Mapping[str, int],
    budget: int,
    min_rank: int,
    max_rank: int,
    utility_gamma: float = 1.0,
) -> Allocation:
    if min_rank <= 0 or max_rank < min_rank:
        raise ValueError(
            "Require 0 < min_rank <= max_rank"
        )

    names = sorted(stats)

    all_costs = [
        int(costs[name])
        for name in names
    ]

    unit = reduce(gcd, all_costs)
    capacity = budget // unit

    # v4.7 (C): gamma=1.0 reproduces the original log1p(rank) shape exactly.
    # gamma<1 raises log1p(rank) to a fractional power, which keeps the
    # utility concave and increasing but makes it saturate faster -- i.e. a
    # more conservative allocator that spreads budget more evenly instead of
    # stacking rank onto whichever module currently looks best. (A tempting
    # alternative, log1p(gamma*rank), was checked numerically and found to
    # move in the *wrong* direction: it keeps the curve in log1p's
    # near-linear low-argument region for longer, so smaller gamma there
    # actually concentrates *more* rank on the top module, not less.) See
    # compute_utility_gamma.
    gamma = float(utility_gamma)

    choices = []

    for name in names:
        rank_cost = int(costs[name]) // unit
        score = max(float(stats[name].score), 1e-8)

        choices.append(
            [
                (
                    rank,
                    rank * rank_cost,
                    score * (math.log1p(rank) ** gamma),
                )
                for rank in range(
                    min_rank,
                    max_rank + 1,
                )
            ]
        )

    minimum_units = sum(
        options[0][1]
        for options in choices
    )

    if minimum_units > capacity:
        minimum_params = minimum_units * unit

        raise ValueError(
            f"Budget {budget:,} cannot fund rank floor; "
            f"needs {minimum_params:,}"
        )

    dynamic_program: Dict[
        int,
        Tuple[float, Tuple[int, ...]],
    ] = {
        0: (0.0, tuple())
    }

    for options in choices:
        next_dynamic_program: Dict[
            int,
            Tuple[float, Tuple[int, ...]],
        ] = {}

        for used, (utility, ranks) in dynamic_program.items():
            for rank, added_units, added_utility in options:
                new_used = used + added_units

                if new_used > capacity:
                    continue

                candidate = (
                    utility + added_utility,
                    ranks + (rank,),
                )

                if (
                    new_used not in next_dynamic_program
                    or candidate[0]
                    > next_dynamic_program[new_used][0]
                ):
                    next_dynamic_program[new_used] = candidate

        if not next_dynamic_program:
            raise RuntimeError(
                "No feasible allocation state"
            )

        dynamic_program = next_dynamic_program

    if capacity in dynamic_program:
        used_units = capacity
    else:
        used_units = max(
            dynamic_program,
            key=lambda key: (
                dynamic_program[key][0],
                key,
            ),
        )

    utility, ranks = dynamic_program[used_units]

    return Allocation(
        rank_pattern={
            name: int(rank)
            for name, rank in zip(names, ranks)
        },
        budget_requested_params=int(budget),
        budget_used_params=int(used_units * unit),
        budget_unused_params=int(
            budget - used_units * unit
        ),
        min_rank=int(min_rank),
        max_rank=int(max_rank),
        utility=float(utility),
    )


# ---------------------------------------------------------------------------
# v4.7 (B): redundancy-aware allocation
# ---------------------------------------------------------------------------

def allocate_redundancy_aware(
    stats: Mapping[str, FisherStat],
    costs: Mapping[str, int],
    budget: int,
    min_rank: int,
    max_rank: int,
    redundancy: Mapping[str, Mapping[str, float]],
    redundancy_strength: float,
) -> Allocation:
    """Greedy budget allocator whose marginal utility for adding rank to a
    module is discounted by how redundant that module already is with
    modules that have already been given extra rank.

    `allocate_exact` treats every module's contribution as independent and
    additive, which is only true if modules capture non-overlapping task
    signal. When two modules are highly correlated in *what they respond
    to* (see FisherMeasurer.compute_redundancy_matrix), stacking rank onto
    both wastes budget on duplicated capacity. This breaks the clean
    separability that makes the exact knapsack DP solvable, so instead of
    an exact DP this uses an incremental marginal-gain greedy strategy
    (the standard near-optimal approach for budget-constrained maximization
    of a function with diminishing/interacting returns): at each step, hand
    one more unit of rank to whichever module currently has the best
    (redundancy-discounted marginal utility) / (cost) ratio.
    """
    if min_rank <= 0 or max_rank < min_rank:
        raise ValueError("Require 0 < min_rank <= max_rank")

    names = sorted(stats)
    all_costs = [int(costs[name]) for name in names]
    unit = reduce(gcd, all_costs)
    capacity = budget // unit

    rank: Dict[str, int] = {name: int(min_rank) for name in names}
    used_units = sum(
        (int(costs[name]) // unit) * int(min_rank)
        for name in names
    )

    if used_units > capacity:
        minimum_params = used_units * unit
        raise ValueError(
            f"Budget {budget:,} cannot fund rank floor; "
            f"needs {minimum_params:,}"
        )

    span = max(1, int(max_rank) - int(min_rank))

    def marginal_gain(name: str) -> float:
        if rank[name] >= max_rank:
            return -math.inf

        score = max(float(stats[name].score), 1e-8)
        base_gain = score * (
            math.log1p(rank[name] + 1) - math.log1p(rank[name])
        )

        weighted_redundancy = 0.0
        weight_sum = 0.0

        for other in names:
            if other == name:
                continue

            extra_rank = max(0, rank[other] - int(min_rank))

            if extra_rank <= 0:
                continue

            weight = extra_rank / span
            weighted_redundancy += (
                redundancy.get(name, {}).get(other, 0.0) * weight
            )
            weight_sum += weight

        avg_redundancy = (
            weighted_redundancy / weight_sum if weight_sum > 0 else 0.0
        )
        discount = max(0.0, 1.0 - float(redundancy_strength) * avg_redundancy)

        cost_units = max(1, int(costs[name]) // unit)

        return (base_gain * discount) / float(cost_units)

    total_utility = 0.0
    operations: List[Dict[str, Any]] = []
    remaining = capacity - used_units

    while remaining > 0:
        candidates = [name for name in names if rank[name] < max_rank]

        if not candidates:
            break

        gains = {name: marginal_gain(name) for name in candidates}

        feasible = {
            name: gain
            for name, gain in gains.items()
            if (int(costs[name]) // unit) <= remaining
        }

        if not feasible:
            break

        best_name = max(feasible, key=lambda name: (feasible[name], name))
        rank[best_name] += 1
        remaining -= int(costs[best_name]) // unit
        total_utility += feasible[best_name] * (
            int(costs[best_name]) // unit
        )

        operations.append(
            {
                "module": best_name,
                "new_rank": rank[best_name],
                "remaining_units": int(remaining),
            }
        )

    used_units = capacity - remaining

    return Allocation(
        rank_pattern=dict(rank),
        budget_requested_params=int(budget),
        budget_used_params=int(used_units * unit),
        budget_unused_params=int(budget - used_units * unit),
        min_rank=int(min_rank),
        max_rank=int(max_rank),
        utility=float(total_utility),
    )


def allocate(
    stats: Mapping[str, FisherStat],
    costs: Mapping[str, int],
    budget: int,
    min_rank: int,
    max_rank: int,
    args: argparse.Namespace,
    redundancy: Optional[Mapping[str, Mapping[str, float]]] = None,
    utility_gamma: float = 1.0,
) -> Allocation:
    """Dispatcher: uses the redundancy-aware greedy allocator (B) when
    enabled and a redundancy matrix is available, otherwise falls back to
    the exact DP allocator with the (possibly task-adaptive, see C)
    utility_gamma. Kept as a thin wrapper so callers don't need to branch.
    """
    if (
        getattr(args, "enable_redundancy_aware_allocation", False)
        and redundancy
    ):
        return allocate_redundancy_aware(
            stats,
            costs,
            budget,
            min_rank,
            max_rank,
            redundancy,
            float(getattr(args, "redundancy_strength", 0.5)),
        )

    return allocate_exact(
        stats,
        costs,
        budget,
        min_rank,
        max_rank,
        utility_gamma=utility_gamma,
    )


# ---------------------------------------------------------------------------
# v4.6 (3): Optuna pruning callback
# ---------------------------------------------------------------------------

class OptunaPruningCallback(TrainerCallback):
    """Reports the running inner-dev metric to Optuna after every evaluation
    and raises optuna.TrialPruned() if the trial is judged unpromising.

    Only usable with single-objective studies; Optuna's built-in pruners are
    not designed for multi-objective studies, so callers must disable pruning
    when --multi_objective is set (this is enforced in MainBOSearch.run).
    """

    def __init__(self, trial: "optuna.Trial", metric_key: str):
        self.trial = trial
        self.metric_key = metric_key
        self._report_index = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return control

        value = metrics.get(self.metric_key)

        if value is None:
            return control

        self._report_index += 1
        self.trial.report(float(value), step=int(state.global_step))

        if self.trial.should_prune():
            raise optuna.TrialPruned(
                f"Pruned at step {state.global_step} "
                f"({self.metric_key}={value:.4f})"
            )

        return control


# ---------------------------------------------------------------------------
# v4.6 (6): Fisher-prior-informed sampler
# ---------------------------------------------------------------------------

class FisherPriorTPESampler(BaseSampler):
    """Wraps Optuna's multivariate TPE sampler, but for the `avg_rank`
    parameter during the random-startup phase, draws from a Gaussian prior
    centered on --reference_avg_rank whose width is scaled by how spread out
    (coefficient of variation) the Fisher utility scores are, instead of a
    plain uniform draw. This injects the Fisher-probe signal directly into
    where BO chooses to *start* looking, rather than only shaping the
    post-hoc objective. After the startup budget is used up (or for every
    other parameter), sampling is fully delegated to TPE as usual.
    """

    def __init__(
        self,
        seed: int,
        n_startup_trials: int,
        reference_avg_rank: int,
        fisher_cv: float,
        prior_strength: float = 1.0,
    ):
        self._tpe = TPESampler(
            seed=seed,
            n_startup_trials=n_startup_trials,
            multivariate=True,
        )
        self._rng = np.random.RandomState(seed)
        self._n_startup = int(n_startup_trials)
        self._reference_avg_rank = float(reference_avg_rank)
        self._fisher_cv = float(fisher_cv)
        self._prior_strength = float(prior_strength)

    def infer_relative_search_space(self, study, trial):
        return self._tpe.infer_relative_search_space(study, trial)

    def sample_relative(self, study, trial, search_space):
        return self._tpe.sample_relative(study, trial, search_space)

    def _num_completed(self, study) -> int:
        return sum(
            1
            for t in study.get_trials(deepcopy=False)
            if t.state == optuna.trial.TrialState.COMPLETE
        )

    def sample_independent(self, study, trial, param_name, param_distribution):
        if param_name != "avg_rank":
            return self._tpe.sample_independent(
                study, trial, param_name, param_distribution
            )

        if self._num_completed(study) >= self._n_startup:
            return self._tpe.sample_independent(
                study, trial, param_name, param_distribution
            )

        low = float(param_distribution.low)
        high = float(param_distribution.high)
        half_width = max(1.0, (high - low) / 2.0)

        reference_cv = 0.30
        cv_scale = float(
            max(0.3, min(2.0, (self._fisher_cv / reference_cv)))
        )
        std = (half_width / 2.0) * cv_scale * self._prior_strength

        value = self._rng.normal(loc=self._reference_avg_rank, scale=max(std, 1e-6))
        value = int(round(value))
        value = max(int(round(low)), min(int(round(high)), value))

        return value

    def reseed_rng(self) -> None:
        self._tpe.reseed_rng()
        self._rng = np.random.RandomState(self._rng.randint(0, 2**31 - 1))


# ---------------------------------------------------------------------------
# v4.6 (5): cross-task warm-start
# ---------------------------------------------------------------------------

def load_warm_start_seeds(
    history_path: Path,
    current_task: str,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    if not history_path.exists():
        return []

    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[Warm-start warning] failed to read history: {exc}")
        return []

    seeds: List[Dict[str, Any]] = []

    for task_name, record in data.items():
        if task_name == current_task:
            continue

        fraction = record.get("avg_rank_fraction")

        if fraction is None:
            continue

        span = max(1, int(args.max_avg_rank) - int(args.min_avg_rank))
        avg_rank = int(round(args.min_avg_rank + float(fraction) * span))
        avg_rank = max(args.min_avg_rank, min(args.max_avg_rank, avg_rank))

        params = {
            "avg_rank": avg_rank,
            "lora_alpha": int(record.get("lora_alpha", 24)),
            "learning_rate": float(record.get("learning_rate", 3e-5)),
            "lora_dropout": float(record.get("lora_dropout", 0.10)),
        }

        seeds.append(
            {
                "source_task": task_name,
                "source_inner_score": record.get("inner_score"),
                "params": params,
            }
        )

    return seeds


def save_warm_start_record(
    history_path: Path,
    task_name: str,
    selected: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    data: Dict[str, Any] = {}

    if history_path.exists():
        try:
            data = json.loads(history_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}

    span = max(1, int(args.max_avg_rank) - int(args.min_avg_rank))
    fraction = (
        float(selected["avg_rank"]) - float(args.min_avg_rank)
    ) / float(span)
    fraction = float(max(0.0, min(1.0, fraction)))

    hyperparameters = selected.get("best_hyperparams", {})

    data[task_name] = {
        "avg_rank_fraction": fraction,
        "avg_rank": int(selected["avg_rank"]),
        "lora_alpha": int(hyperparameters.get("lora_alpha", 24)),
        "learning_rate": float(hyperparameters.get("learning_rate", 3e-5)),
        "lora_dropout": float(hyperparameters.get("lora_dropout", 0.10)),
        "inner_score": float(selected.get("inner_score", -1.0)),
    }

    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"\n💾 [Warm-start] saved {task_name} "
        f"(avg_rank_fraction={fraction:.3f}) to {history_path}"
    )


# ---------------------------------------------------------------------------
# v4.6 (2): Pareto-front selection helpers for multi-objective BO
# ---------------------------------------------------------------------------

def select_from_pareto(
    pareto_records: Sequence[Dict[str, Any]],
    reference_budget: int,
    param_penalty_weight: float,
) -> Dict[str, Any]:
    """Pick a single deployable point from the Pareto front.

    This selection is *post-hoc only*: it never influences which points BO
    explores or which trials count as Pareto-optimal (that is purely
    accuracy vs. params, unweighted). It reuses the familiar
    `inner_score - penalty * relative_excess` form only to rank points that
    are already Pareto-optimal, i.e. as a tie-breaking / knee-point rule.
    """
    if not pareto_records:
        raise RuntimeError("Empty Pareto front; cannot select a candidate")

    scored = []

    for record in pareto_records:
        inner_score = float(record["inner_score"])
        lora_params = float(record["lora_only_params"])

        relative_excess = max(
            0.0,
            (lora_params - reference_budget) / max(float(reference_budget), 1.0),
        )

        post_hoc_fitness = inner_score - param_penalty_weight * relative_excess

        scored.append((post_hoc_fitness, record))

    scored.sort(key=lambda item: item[0], reverse=True)

    return scored[0][1]


class MainBOSearch:
    def __init__(
        self,
        args: argparse.Namespace,
        tokenizer: Any,
        train: Dataset,
        dev: Dataset,
        device: torch.device,
        targets: Sequence[str],
        stats: Mapping[str, FisherStat],
        costs: Mapping[str, int],
        fisher_cv: float = 0.0,
        redundancy: Optional[Mapping[str, Mapping[str, float]]] = None,
        utility_gamma: float = 1.0,
    ):
        self.args = args
        self.tokenizer = tokenizer
        self.train = train
        self.dev = dev
        self.device = device

        self.targets = list(targets)
        self.stats = dict(stats)
        self.costs = dict(costs)
        self.fisher_cv = float(fisher_cv)
        self.redundancy = redundancy
        self.utility_gamma = float(utility_gamma)

        self.metric_name, self.metric_key = task_metric(
            args.task_name
        )

        self.compute_metrics = metric_fn(args.task_name)

        self.reference_budget = budget_from_avg(
            self.costs,
            args.reference_avg_rank,
        )

        self.history: List[Dict[str, Any]] = []
        self.multi_objective = bool(getattr(args, "multi_objective", False))
        self.bo_phase_seconds: float = 0.0

    def suggest(
        self,
        trial: optuna.Trial,
    ) -> Dict[str, Any]:
        config = {
            "avg_rank": trial.suggest_int(
                "avg_rank",
                self.args.min_avg_rank,
                self.args.max_avg_rank,
            ),
            "lora_alpha": trial.suggest_int(
                "lora_alpha",
                16,
                32,
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                1.5e-5,
                6.0e-5,
                log=True,
            ),
            "lora_dropout": trial.suggest_float(
                "lora_dropout",
                0.05,
                0.20,
            ),
        }

        if (
            getattr(self.args, "method_version", "v4.4") == "v4.5"
            and self.args.enable_group_smoothing
            and self.args.search_smoothing_strength
        ):
            config["smoothing_strength"] = float(
                trial.suggest_categorical(
                    "smoothing_strength",
                    parse_float_choices(
                        self.args.smoothing_strength_choices
                    ),
                )
            )
        else:
            config["smoothing_strength"] = float(
                getattr(self.args, "smoothing_strength", 0.0)
            )

        return config

    def build_allocation(
        self,
        avg_rank: int,
        smoothing_strength: float,
    ) -> Tuple[Allocation, Allocation, Dict[str, Any]]:
        raw_allocation = allocate(
            self.stats,
            self.costs,
            budget_from_avg(
                self.costs,
                int(avg_rank),
            ),
            self.args.min_module_rank,
            self.args.max_module_rank,
            self.args,
            redundancy=self.redundancy,
            utility_gamma=self.utility_gamma,
        )

        allocation, smoothing_info = apply_optional_group_smoothing(
            self.args,
            raw_allocation,
            self.costs,
            self.stats,
            float(smoothing_strength),
        )

        return raw_allocation, allocation, smoothing_info

    def objective(
        self,
        trial: optuna.Trial,
    ):
        trial_start_time = time.perf_counter()
        config = self.suggest(trial)

        model = None
        trainer = None

        try:
            seed_all(self.args.seed)

            (
                raw_allocation,
                allocation,
                smoothing_info,
            ) = self.build_allocation(
                config["avg_rank"],
                config.get("smoothing_strength", 0.0),
            )

            fallback_rank = int(
                round(
                    np.mean(
                        list(
                            allocation.rank_pattern.values()
                        )
                    )
                )
            )

            print(
                f"\n🔬 BO {trial.number + 1}/{self.args.n_trials}: "
                f"avg_rank={config['avg_rank']}, "
                f"budget={allocation.budget_used_params:,}, "
                f"alpha={config['lora_alpha']}, "
                f"lr={config['learning_rate']:.2e}, "
                f"drop={config['lora_dropout']:.3f}, "
                f"smooth={config.get('smoothing_strength', 0.0):.2f}"
            )

            if smoothing_info.get("applied"):
                print(
                    "   🧩 group smoothing: "
                    f"{smoothing_info['raw_rank_summary']} -> "
                    f"{smoothing_info['smoothed_rank_summary']}"
                )

            model = make_lora(
                self.args.model_name,
                self.args.task_name,
                self.targets,
                config["lora_alpha"],
                config["lora_dropout"],
                fallback_rank,
                allocation.rank_pattern,
                self.args.local_files_only,
            )

            verification = verify_pattern(
                model,
                allocation.rank_pattern,
                f"BO trial {trial.number + 1}",
            )

            trainable, total = param_summary(
                model,
                f"BO trial {trial.number + 1}",
            )

            model.to(self.device)

            trial_dir = str(
                Path(self.args.output_dir)
                / "bo_temp"
                / f"trial_{trial.number + 1}"
            )

            eval_steps = max(100, self.args.bo_steps // 4)

            training_args = TrainingArguments(
                output_dir=trial_dir,
                max_steps=self.args.bo_steps,
                num_train_epochs=1,
                per_device_train_batch_size=16,
                gradient_accumulation_steps=2,
                per_device_eval_batch_size=64,
                learning_rate=config["learning_rate"],
                logging_steps=max(
                    100,
                    self.args.bo_steps // 4,
                ),
                save_strategy="no",
                evaluation_strategy="steps",
                eval_steps=eval_steps,
                report_to="none",
                no_cuda=(self.device.type == "cpu"),
                disable_tqdm=True,
                lr_scheduler_type="cosine",
                warmup_ratio=0.06,
                weight_decay=0.01,
                max_grad_norm=1.0,
                dataloader_num_workers=0,
                label_smoothing_factor=self.args.label_smoothing,
                seed=self.args.seed,
                data_seed=self.args.seed,
            )

            optimizer = make_optimizer(
                model,
                config["learning_rate"],
            )

            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                max(
                    1,
                    int(self.args.bo_steps * 0.06),
                ),
                self.args.bo_steps,
            )

            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=self.train,
                eval_dataset=self.dev,
                tokenizer=self.tokenizer,
                data_collator=default_data_collator,
                compute_metrics=self.compute_metrics,
                optimizers=(optimizer, scheduler),
            )

            # v4.6 (3): optional mid-training pruning. Only wired up for
            # single-objective studies -- see run() for the guard that keeps
            # this disabled whenever --multi_objective is set.
            if getattr(self.args, "enable_pruning", False) and not self.multi_objective:
                trainer.add_callback(
                    OptunaPruningCallback(trial, self.metric_key)
                )

            trainer.train()

            metrics = trainer.evaluate()

            inner_score = float(
                metrics.get(
                    self.metric_key,
                    -1.0,
                )
            )
            relative_excess = max(
                0.0,
                (
                    allocation.budget_used_params
                    - self.reference_budget
                )
                / max(
                    float(self.reference_budget),
                    1.0,
                ),
            )

            parameter_penalty = (
                float(self.args.param_penalty_weight)
                * relative_excess
            )
            fitness = inner_score - parameter_penalty

            record = {
                "trial": trial.number + 1,
                "config": config,
                "avg_rank": config["avg_rank"],
                "inner_score": inner_score,
                "param_penalty": parameter_penalty,
                "fitness": fitness,
                "lora_only_params": verification[
                    "lora_only_params"
                ],
                "trainable_params": trainable,
                "total_params": total,
                "budget_requested_params": allocation.budget_requested_params,
                "budget_used_params": allocation.budget_used_params,
                "budget_unused_params": allocation.budget_unused_params,
                "raw_budget_used_params": raw_allocation.budget_used_params,
                "rank_pattern": allocation.rank_pattern,
                "raw_rank_pattern": raw_allocation.rank_pattern,
                "rank_summary": verification[
                    "rank_summary"
                ],
                "raw_rank_summary": rank_summary(
                    raw_allocation.rank_pattern
                ),
                "group_smoothing": smoothing_info,
                "metrics": metrics,
                "trial_duration_seconds": float(
                    time.perf_counter() - trial_start_time
                ),
            }

            self.history.append(record)

            trial.set_user_attr(
                "record",
                record,
            )

            print(
                f"   📊 inner-dev={inner_score:.4f}, "
                f"penalty={parameter_penalty:.4f}, "
                f"fitness={fitness:.4f}"
            )

            if self.multi_objective:
                # (2): return the two raw objectives directly. No penalty
                # weight shapes the search here -- the trade-off is left
                # entirely to the Pareto front, and only used post-hoc
                # (see select_from_pareto) to pick a single deployment point.
                return inner_score, float(allocation.budget_used_params)

            return fitness

        except optuna.TrialPruned:
            # Let Optuna's own pruning machinery handle this; do not treat
            # it as a failed trial. Still log the duration so you can see
            # directly how much wall time pruning is saving you vs a full
            # trial (compare against "trial_duration_seconds" on completed
            # trials in the same run).
            self.history.append(
                {
                    "trial": trial.number + 1,
                    "config": config,
                    "pruned": True,
                    "trial_duration_seconds": float(
                        time.perf_counter() - trial_start_time
                    ),
                }
            )
            raise

        except Exception as exc:
            import traceback

            traceback.print_exc()

            self.history.append(
                {
                    "trial": trial.number + 1,
                    "config": config,
                    "fitness": -1.0,
                    "error": str(exc),
                    "trial_duration_seconds": float(
                        time.perf_counter() - trial_start_time
                    ),
                }
            )

            if self.multi_objective:
                return -1.0, float("inf")

            return -1.0

        finally:
            del trainer
            del model
            clear_memory()

    def _build_sampler(self):
        if getattr(self.args, "enable_fisher_prior_sampler", False):
            print(
                "\n🧭 [Sampler] Fisher-prior-informed sampler enabled "
                f"(fisher_cv={self.fisher_cv:.4f}, "
                f"strength={self.args.fisher_prior_strength})"
            )
            return FisherPriorTPESampler(
                seed=self.args.seed,
                n_startup_trials=self.args.n_startup,
                reference_avg_rank=self.args.reference_avg_rank,
                fisher_cv=self.fisher_cv,
                prior_strength=self.args.fisher_prior_strength,
            )

        return TPESampler(
            seed=self.args.seed,
            n_startup_trials=self.args.n_startup,
            multivariate=True,
        )

    def _build_pruner(self):
        if not getattr(self.args, "enable_pruning", False):
            return optuna.pruners.NopPruner()

        if self.multi_objective:
            print(
                "[Warning] --enable_pruning is not supported together with "
                "--multi_objective (Optuna pruners assume a single scalar "
                "objective); pruning is disabled for this run."
            )
            return optuna.pruners.NopPruner()

        if self.args.pruner_type == "hyperband":
            return optuna.pruners.HyperbandPruner(
                min_resource=1,
                max_resource=max(1, self.args.bo_steps),
                reduction_factor=3,
            )

        return optuna.pruners.MedianPruner(
            n_startup_trials=self.args.n_startup,
            n_warmup_steps=self.args.pruner_warmup_steps,
        )

    def _load_warm_start_seeds(self) -> List[Dict[str, Any]]:
        if not getattr(self.args, "enable_warm_start", False):
            return []

        history_path = Path(self.args.warm_start_history_path)
        seeds = load_warm_start_seeds(
            history_path,
            self.args.task_name,
            self.args,
        )

        if seeds:
            print(
                f"\n🌱 [Warm-start] loaded {len(seeds)} seed(s) from "
                f"other tasks in {history_path}"
            )

            for seed in seeds:
                print(
                    f"   from {seed['source_task']} "
                    f"(inner_score={seed['source_inner_score']}): "
                    f"{seed['params']}"
                )
        else:
            print(
                f"\n🌱 [Warm-start] no prior-task history found at "
                f"{history_path} (this is normal for the first task run)"
            )

        return seeds

    def run(
        self,
    ) -> Tuple[
        Dict[str, Any],
        Allocation,
        List[Dict[str, Any]],
    ]:
        print(
            "\n"
            + "=" * 88
            + "\n🤖 Phase 1: BO over total capacity + hyperparameters\n"
            + "=" * 88
        )

        print(
            f"  inner train/dev="
            f"{len(self.train)}/{len(self.dev)}; "
            f"avg rank range="
            f"[{self.args.min_avg_rank},"
            f"{self.args.max_avg_rank}]"
        )

        print(
            f"  reference budget="
            f"{self.reference_budget:,}; "
            f"penalty weight="
            f"{self.args.param_penalty_weight}; "
            f"multi_objective={self.multi_objective}"
        )

        sampler = self._build_sampler()
        pruner = self._build_pruner()

        if self.multi_objective:
            study = optuna.create_study(
                directions=["maximize", "minimize"],
                sampler=sampler,
                pruner=pruner,
            )
        else:
            study = optuna.create_study(
                direction="maximize",
                sampler=sampler,
                pruner=pruner,
            )

        initial_trial = {
            "avg_rank": min(
                max(
                    self.args.reference_avg_rank,
                    self.args.min_avg_rank,
                ),
                self.args.max_avg_rank,
            ),
            "lora_alpha": 26,
            "learning_rate": 4e-5,
            "lora_dropout": 0.10,
        }

        if (
            getattr(self.args, "method_version", "v4.4") == "v4.5"
            and self.args.enable_group_smoothing
            and self.args.search_smoothing_strength
        ):
            choices = parse_float_choices(
                self.args.smoothing_strength_choices
            )
            initial_strength = float(self.args.smoothing_strength)
            nearest = min(
                choices,
                key=lambda value: abs(value - initial_strength),
            )
            initial_trial["smoothing_strength"] = nearest

        study.enqueue_trial(initial_trial)

        # v4.6 (5): cross-task warm-start seeds, enqueued after the
        # reference-budget seed so the reference point is still tried first.
        for seed in self._load_warm_start_seeds():
            study.enqueue_trial(dict(seed["params"]))

        bo_phase_start_time = time.perf_counter()

        study.optimize(
            self.objective,
            n_trials=self.args.n_trials,
            timeout=getattr(self.args, "bo_time_budget_seconds", None),
            show_progress_bar=False,
        )

        bo_phase_elapsed = time.perf_counter() - bo_phase_start_time
        completed_count = sum(
            1
            for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        )

        print(
            f"\n⏱️  [Phase 1 timing] {bo_phase_elapsed:.1f}s wall-clock, "
            f"{completed_count}/{len(study.trials)} trial(s) completed"
            + (
                f" (stopped early by --bo_time_budget_seconds="
                f"{self.args.bo_time_budget_seconds:.0f})"
                if getattr(self.args, "bo_time_budget_seconds", None)
                and completed_count < self.args.n_trials
                else ""
            )
        )

        self.bo_phase_seconds = float(bo_phase_elapsed)

        if self.multi_objective:
            return self._finalize_multi_objective(study)

        return self._finalize_single_objective(study)

    def _finalize_single_objective(
        self,
        study: "optuna.Study",
    ) -> Tuple[Dict[str, Any], Allocation, List[Dict[str, Any]]]:
        candidates = [
            trial
            for trial in study.trials
            if trial.state
            == optuna.trial.TrialState.COMPLETE
            and trial.value is not None
            and trial.value > -0.5
        ]

        if not candidates:
            raise RuntimeError("All BO trials failed")

        best = max(
            candidates,
            key=lambda trial: float(trial.value),
        )

        hyperparameters = {
            "lora_alpha": int(best.params["lora_alpha"]),
            "learning_rate": float(
                best.params["learning_rate"]
            ),
            "lora_dropout": float(
                best.params["lora_dropout"]
            ),
        }

        best_smoothing_strength = float(
            best.params.get(
                "smoothing_strength",
                getattr(self.args, "smoothing_strength", 0.0),
            )
        )

        (
            raw_allocation,
            allocation,
            smoothing_info,
        ) = self.build_allocation(
            int(best.params["avg_rank"]),
            best_smoothing_strength,
        )

        record = dict(
            best.user_attrs.get(
                "record",
                {},
            )
        )

        selected = {
            "avg_rank": int(best.params["avg_rank"]),
            "fitness": float(best.value),
            "inner_score": float(
                record.get(
                    "inner_score",
                    -1.0,
                )
            ),
            "param_penalty": float(
                record.get(
                    "param_penalty",
                    0.0,
                )
            ),
            "lora_only_params": int(
                record.get(
                    "lora_only_params",
                    allocation.budget_used_params,
                )
            ),
            "rank_summary": rank_summary(
                allocation.rank_pattern
            ),
            "raw_rank_summary": rank_summary(
                raw_allocation.rank_pattern
            ),
            "raw_lora_only_params": int(
                raw_allocation.budget_used_params
            ),
            "group_smoothing": smoothing_info,
            "best_hyperparams": hyperparameters,
            "selection_mode": "single_objective_fitness",
        }

        print(
            f"\n🏆 selected: "
            f"avg_rank={selected['avg_rank']}, "
            f"inner={selected['inner_score']:.6f}, "
            f"fitness={selected['fitness']:.6f}, "
            f"LoRA={allocation.budget_used_params:,}"
        )

        return selected, allocation, self.history

    def _finalize_multi_objective(
        self,
        study: "optuna.Study",
    ) -> Tuple[Dict[str, Any], Allocation, List[Dict[str, Any]]]:
        pareto_trials = [
            trial
            for trial in study.best_trials
            if trial.values is not None
        ]

        if not pareto_trials:
            raise RuntimeError("All BO trials failed (empty Pareto front)")

        pareto_records: List[Dict[str, Any]] = []

        for trial in pareto_trials:
            record = dict(trial.user_attrs.get("record", {}))

            if not record:
                # trial succeeded but somehow has no record (shouldn't
                # normally happen); fall back to the raw objective values.
                record = {
                    "trial": trial.number + 1,
                    "avg_rank": trial.params.get("avg_rank"),
                    "inner_score": float(trial.values[0]),
                    "lora_only_params": float(trial.values[1]),
                    "config": trial.params,
                }

            pareto_records.append(record)

        print(
            f"\n🌈 [Pareto front] {len(pareto_records)} non-dominated "
            f"trial(s) found:"
        )

        for record in sorted(
            pareto_records,
            key=lambda r: r.get("lora_only_params", 0),
        ):
            print(
                f"   avg_rank={record.get('avg_rank')}, "
                f"inner={record.get('inner_score', 0.0):.4f}, "
                f"LoRA={record.get('lora_only_params', 0):,.0f}"
            )

        chosen_record = select_from_pareto(
            pareto_records,
            self.reference_budget,
            float(self.args.param_penalty_weight),
        )

        chosen_config = chosen_record.get("config", {})
        avg_rank = int(chosen_record["avg_rank"])
        smoothing_strength = float(
            chosen_config.get(
                "smoothing_strength",
                getattr(self.args, "smoothing_strength", 0.0),
            )
        )

        (
            raw_allocation,
            allocation,
            smoothing_info,
        ) = self.build_allocation(avg_rank, smoothing_strength)

        hyperparameters = {
            "lora_alpha": int(chosen_config.get("lora_alpha", 26)),
            "learning_rate": float(chosen_config.get("learning_rate", 4e-5)),
            "lora_dropout": float(chosen_config.get("lora_dropout", 0.10)),
        }

        relative_excess = max(
            0.0,
            (
                allocation.budget_used_params - self.reference_budget
            ) / max(float(self.reference_budget), 1.0),
        )
        param_penalty = float(self.args.param_penalty_weight) * relative_excess
        inner_score = float(chosen_record.get("inner_score", -1.0))

        selected = {
            "avg_rank": avg_rank,
            "fitness": inner_score - param_penalty,
            "inner_score": inner_score,
            "param_penalty": param_penalty,
            "lora_only_params": int(
                chosen_record.get(
                    "lora_only_params",
                    allocation.budget_used_params,
                )
            ),
            "rank_summary": rank_summary(allocation.rank_pattern),
            "raw_rank_summary": rank_summary(raw_allocation.rank_pattern),
            "raw_lora_only_params": int(raw_allocation.budget_used_params),
            "group_smoothing": smoothing_info,
            "best_hyperparams": hyperparameters,
            "selection_mode": "multi_objective_pareto_post_hoc_knee",
            "pareto_front": pareto_records,
        }

        print(
            f"\n🏆 selected (from Pareto front): "
            f"avg_rank={selected['avg_rank']}, "
            f"inner={selected['inner_score']:.6f}, "
            f"LoRA={allocation.budget_used_params:,}"
        )

        return selected, allocation, self.history


def prepare_data(
    args: argparse.Namespace,
) -> Tuple[Any, Dataset, Dataset]:
    print("\n📂 Loading GLUE dataset...")

    raw = load_dataset(
        "glue",
        args.task_name,
    )

    tokenizer = load_tokenizer(
        args.model_name,
        args.local_files_only,
    )

    first_key, second_key = TASK_KEYS[
        args.task_name
    ]

    def preprocess(
        examples: Dict[str, List[Any]],
    ) -> Dict[str, Any]:
        if second_key is None:
            return tokenizer(
                examples[first_key],
                truncation=True,
                padding="max_length",
                max_length=128,
            )

        return tokenizer(
            examples[first_key],
            examples[second_key],
            truncation=True,
            padding="max_length",
            max_length=128,
        )

    raw = raw.map(
        preprocess,
        batched=True,
    )

    validation_key = (
        "validation_matched"
        if args.task_name == "mnli"
        else "validation"
    )

    return (
        tokenizer,
        raw["train"],
        raw[validation_key],
    )


def inner_split(
    train: Dataset,
    args: argparse.Namespace,
) -> Tuple[Dataset, Dataset]:
    count = min(
        int(args.search_max_samples),
        len(train),
    )

    pool = train.shuffle(
        seed=args.seed
    ).select(
        range(count)
    )

    test_size = min(
        max(
            1,
            int(
                round(
                    count
                    * args.inner_dev_fraction
                )
            ),
        ),
        count - 1,
    )

    split_kwargs: Dict[str, Any] = {
        "test_size": test_size,
        "seed": args.seed,
    }

    if args.task_name != "stsb":
        split_kwargs["stratify_by_column"] = "label"

    try:
        split = pool.train_test_split(
            **split_kwargs
        )

    except Exception as exc:
        print(
            f"[inner split warning] "
            f"no stratification: {exc}"
        )

        split_kwargs.pop(
            "stratify_by_column",
            None,
        )

        split = pool.train_test_split(
            **split_kwargs
        )

    print(
        f"[Inner split] "
        f"pool={count}, "
        f"train={len(split['train'])}, "
        f"dev={len(split['test'])}; "
        f"official validation untouched"
    )

    return split["train"], split["test"]


def final_train(
    args: argparse.Namespace,
    tokenizer: Any,
    train: Dataset,
    official_dev: Dataset,
    device: torch.device,
    targets: Sequence[str],
    allocation: Allocation,
    hyperparameters: Mapping[str, Any],
) -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
    int,
    int,
]:
    print(
        "\n"
        + "=" * 88
        + "\n🚀 Phase 2: final retraining on full GLUE train\n"
        + "=" * 88
    )

    seed_all(args.seed)

    fallback_rank = int(
        round(
            np.mean(
                list(
                    allocation.rank_pattern.values()
                )
            )
        )
    )

    model = make_lora(
        args.model_name,
        args.task_name,
        targets,
        int(hyperparameters["lora_alpha"]),
        float(hyperparameters["lora_dropout"]),
        fallback_rank,
        allocation.rank_pattern,
        args.local_files_only,
    )

    verification = verify_pattern(
        model,
        allocation.rank_pattern,
        "final model",
    )

    trainable_before, total_before = param_summary(
        model,
        "final before",
    )

    model.to(device)

    if args.full_train_epochs is None:
        epochs = TASK_EPOCHS[args.task_name]
    else:
        epochs = int(args.full_train_epochs)

    total_steps = (
        math.ceil(len(train) / (16 * 2))
        * epochs
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=64,
        learning_rate=float(
            hyperparameters["learning_rate"]
        ),
        logging_steps=200,
        save_strategy="no",
        evaluation_strategy="no",
        report_to="none",
        no_cuda=(device.type == "cpu"),
        lr_scheduler_type="cosine",
        warmup_ratio=0.06,
        weight_decay=0.01,
        max_grad_norm=1.0,
        dataloader_num_workers=0,
        label_smoothing_factor=args.label_smoothing,
        seed=args.seed,
        data_seed=args.seed,
    )

    optimizer = make_optimizer(
        model,
        float(hyperparameters["learning_rate"]),
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        max(
            1,
            int(total_steps * 0.06),
        ),
        total_steps,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=official_dev,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=metric_fn(args.task_name),
        optimizers=(optimizer, scheduler),
    )

    print(
        f"  fixed epochs={epochs}, "
        f"steps={total_steps}; "
        f"official validation evaluated once "
        f"after training"
    )

    trainer.train()

    metrics = trainer.evaluate(
        official_dev,
        metric_key_prefix="eval",
    )

    trainable_after, total_after = param_summary(
        model,
        "final after",
    )

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    del trainer
    del model
    clear_memory()

    if total_before != total_after:
        print(
            f"[Warning] total parameter count changed: "
            f"{total_before} -> {total_after}"
        )

    return (
        metrics,
        verification,
        trainable_before,
        trainable_after,
    )


def dump(
    path: Path,
    data: Mapping[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "v4.4 main: BO selects total LoRA capacity; "
            "Fisher allocates module ranks"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--model_name",
        default="microsoft/deberta-v3-base",
    )

    parser.add_argument(
        "--task_name",
        default="sst2",
        choices=sorted(TASK_KEYS),
    )

    parser.add_argument(
        "--use_gpu",
        action="store_true",
    )

    parser.add_argument(
        "--local_files_only",
        action="store_true",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output_dir",
        default="./bo_nas_results_v4_4_main",
    )

    parser.add_argument(
        "--warmup_rank",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--warmup_alpha",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--warmup_dropout",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--warmup_lr",
        type=float,
        default=3e-5,
    )

    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--warmup_batch_size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--n_probe_samples",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--probe_batch_size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--confidence_lambda",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--search_max_samples",
        type=int,
        default=30000,
    )

    parser.add_argument(
        "--inner_dev_fraction",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--min_avg_rank",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--max_avg_rank",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--min_module_rank",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--max_module_rank",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--reference_avg_rank",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--param_penalty_weight",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--n_trials",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--n_startup",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--bo_steps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--full_train_epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--method_version",
        default="v4.4",
        choices=["v4.4", "v4.5"],
        help=(
            "v4.4 keeps the original Fisher module allocation; "
            "v4.5 can optionally apply layer-group smoothing."
        ),
    )

    parser.add_argument(
        "--enable_group_smoothing",
        action="store_true",
        help=(
            "Enable optional layer-group smoothing after Fisher allocation. "
            "This does not force higher ranks by itself."
        ),
    )

    parser.add_argument(
        "--smoothing_strength",
        type=float,
        default=0.0,
        help=(
            "Interpolation strength beta: "
            "r_new = round((1-beta)*r_raw + beta*r_group_mean)."
        ),
    )

    parser.add_argument(
        "--search_smoothing_strength",
        action="store_true",
        help=(
            "Let BO search smoothing_strength using "
            "--smoothing_strength_choices."
        ),
    )

    parser.add_argument(
        "--smoothing_strength_choices",
        default="0.0,0.25,0.5,0.75",
        help=(
            "Comma-separated candidate beta values used when "
            "--search_smoothing_strength is enabled."
        ),
    )

    parser.add_argument(
        "--smoothing_groups",
        default="0-3,4-7,8-11",
        help=(
            "Layer groups used for smoothing, e.g. '0-3,4-7,8-11'."
        ),
    )

    parser.add_argument(
        "--smoothing_trigger_variance",
        type=float,
        default=-1.0,
        help=(
            "Only apply smoothing if raw rank-pattern variance is at least "
            "this value. Negative value disables the trigger."
        ),
    )

    parser.add_argument(
        "--disable_smoothing_budget_repair",
        action="store_true",
        help=(
            "Disable budget repair after smoothing. By default, v4.5 repairs "
            "smoothed ranks to preserve the selected LoRA-only budget."
        ),
    )

    # -- v4.6 (1): Fisher-spread-aware dynamic avg_rank search range --
    parser.add_argument(
        "--enable_dynamic_range",
        action="store_true",
        help=(
            "After the Fisher probe, rescale [min_avg_rank, max_avg_rank] "
            "around --reference_avg_rank based on how spread out (CV) the "
            "Fisher utility scores are. Concentrated scores -> narrower "
            "range; spread-out scores -> wider range."
        ),
    )

    parser.add_argument(
        "--dynamic_range_sensitivity",
        type=float,
        default=1.0,
        help=(
            "Multiplier applied to the Fisher-CV-based range scale factor "
            "(only used when --enable_dynamic_range is set)."
        ),
    )

    # -- v4.6 (2): multi-objective BO --
    parser.add_argument(
        "--multi_objective",
        action="store_true",
        help=(
            "Run BO as multi-objective (maximize inner-dev metric, minimize "
            "LoRA-only params) instead of a single scalar fitness. Logs the "
            "full Pareto front and selects a deployment point post-hoc. "
            "Cannot be combined with --enable_pruning."
        ),
    )

    # -- v4.6 (3): Optuna pruning --
    parser.add_argument(
        "--enable_pruning",
        action="store_true",
        help=(
            "Enable Optuna trial pruning based on intermediate inner-dev "
            "evaluations during BO training. Ignored if --multi_objective "
            "is also set."
        ),
    )

    parser.add_argument(
        "--pruner_type",
        default="median",
        choices=["median", "hyperband"],
        help="Which Optuna pruner to use when --enable_pruning is set.",
    )

    parser.add_argument(
        "--pruner_warmup_steps",
        type=int,
        default=1,
        help=(
            "Number of evaluation reports to wait before MedianPruner is "
            "allowed to prune a trial."
        ),
    )

    # -- v4.6 (5): cross-task warm-start --
    parser.add_argument(
        "--enable_warm_start",
        action="store_true",
        help=(
            "Seed this task's BO study with good configs found for other "
            "GLUE tasks, read from --warm_start_history_path."
        ),
    )

    parser.add_argument(
        "--warm_start_history_path",
        default="./bo_nas_results_v4_4_main/warm_start_history.json",
        help=(
            "Shared JSON file used to read/write cross-task warm-start "
            "seeds. Point every task's run at the same path to build up "
            "history."
        ),
    )

    # -- v4.6 (6): Fisher-prior-informed sampler --
    parser.add_argument(
        "--enable_fisher_prior_sampler",
        action="store_true",
        help=(
            "Use a custom sampler that draws avg_rank from a Gaussian prior "
            "centered on --reference_avg_rank (width scaled by Fisher-score "
            "CV) during the random-startup phase, instead of uniform "
            "random. Falls back to TPE for every other parameter/phase."
        ),
    )

    parser.add_argument(
        "--fisher_prior_strength",
        type=float,
        default=1.0,
        help=(
            "Multiplier on the Fisher-prior sampler's Gaussian std-dev "
            "(only used when --enable_fisher_prior_sampler is set)."
        ),
    )

    # -- v4.7 (A): empirical-Bayes shrinkage of Fisher scores --
    parser.add_argument(
        "--enable_score_shrinkage",
        action="store_true",
        help=(
            "Shrink each module's Fisher score toward the grand mean, "
            "weighted by that module's own estimation uncertainty "
            "(log-Fisher standard error). Makes the allocator robust to "
            "noisy Fisher probes on small tasks (CoLA/RTE/MRPC-like)."
        ),
    )

    parser.add_argument(
        "--shrinkage_tau",
        type=float,
        default=None,
        help=(
            "Shrinkage scale tau in w=1/(1+(se/tau)^2). Defaults to the "
            "median log-Fisher SE across modules when not given, so the "
            "shrinkage strength self-calibrates per task."
        ),
    )

    # -- v4.7 (C): task-difficulty-adaptive utility curvature --
    parser.add_argument(
        "--enable_adaptive_curvature",
        action="store_true",
        help=(
            "Let the allocator's marginal-utility curve (log1p(rank)**gamma) "
            "saturate faster (smaller gamma) for tasks with high Fisher-"
            "score CV and/or little inner-train data, instead of always "
            "using the fixed log1p(rank) shape (gamma=1)."
        ),
    )

    parser.add_argument(
        "--curvature_kappa_cv",
        type=float,
        default=1.0,
        help="Sensitivity of gamma to Fisher-score CV (higher = more reactive).",
    )

    parser.add_argument(
        "--curvature_kappa_data",
        type=float,
        default=1.0,
        help="Sensitivity of gamma to inner-train dataset size.",
    )

    parser.add_argument(
        "--reference_data_size",
        type=float,
        default=20000,
        help=(
            "Inner-train sample count treated as the 'large task' anchor "
            "for --enable_adaptive_curvature; tasks with fewer samples "
            "push gamma down (more conservative allocator)."
        ),
    )

    parser.add_argument(
        "--gamma_min",
        type=float,
        default=0.3,
        help="Lower clamp for the adaptive utility curvature gamma.",
    )

    parser.add_argument(
        "--gamma_max",
        type=float,
        default=1.0,
        help="Upper clamp for the adaptive utility curvature gamma.",
    )

    # -- v4.7 (B): redundancy-aware allocation --
    parser.add_argument(
        "--enable_redundancy_aware_allocation",
        action="store_true",
        help=(
            "Replace the exact per-module-independent DP allocator with a "
            "marginal-gain greedy allocator that discounts a module's "
            "utility by how redundant it is with modules that already "
            "received extra rank (redundancy = correlation of per-batch "
            "Fisher signal across the probe, i.e. do they fire on the same "
            "examples)."
        ),
    )

    parser.add_argument(
        "--redundancy_strength",
        type=float,
        default=0.5,
        help=(
            "How strongly redundancy discounts marginal utility in "
            "allocate_redundancy_aware, in [0, 1]. 0 disables the discount "
            "(falls back to plain greedy); only used when "
            "--enable_redundancy_aware_allocation is set."
        ),
    )

    # -- v4.8: wall-clock time control --
    parser.add_argument(
        "--bo_time_budget_seconds",
        type=float,
        default=None,
        help=(
            "Hard wall-clock ceiling for Phase 1 (BO search) in seconds. "
            "Optuna stops starting new trials once this is exceeded, even "
            "if --n_trials hasn't been reached yet (a trial already running "
            "is allowed to finish; this does not interrupt it mid-training). "
            "Phase 0 (Fisher probe) and Phase 2 (final retrain) are not "
            "affected by this budget since their cost is fixed and known "
            "up front. Leave unset for no time limit (n_trials only)."
        ),
    )

    return parser.parse_args()


def method_label(args: argparse.Namespace) -> str:
    if (
        getattr(args, "method_version", "v4.4") == "v4.5"
        and getattr(args, "enable_group_smoothing", False)
    ):
        base = (
            "v4.5_fisher_guided_budget_allocation_"
            "bo_nas_with_optional_group_smoothing"
        )
    else:
        base = "v4.4_fisher_guided_budget_and_allocation_bo_nas"

    extras = []

    if getattr(args, "enable_dynamic_range", False):
        extras.append("dynrange")

    if getattr(args, "multi_objective", False):
        extras.append("pareto")

    if getattr(args, "enable_pruning", False) and not getattr(
        args, "multi_objective", False
    ):
        extras.append("pruned")

    if getattr(args, "enable_warm_start", False):
        extras.append("warmstart")

    if getattr(args, "enable_fisher_prior_sampler", False):
        extras.append("fisherprior")

    v46_label = base + ("_v4.6[" + "+".join(extras) + "]" if extras else "")

    own_mechanisms = []

    if getattr(args, "enable_score_shrinkage", False):
        own_mechanisms.append("shrinkage")

    if getattr(args, "enable_adaptive_curvature", False):
        own_mechanisms.append("curvature")

    if getattr(args, "enable_redundancy_aware_allocation", False):
        own_mechanisms.append("redundancy")

    if own_mechanisms:
        return v46_label + "_v4.7[" + "+".join(own_mechanisms) + "]"

    return v46_label


def main() -> None:
    args = parse_args()
    method_name = method_label(args)

    if (
        args.method_version == "v4.5"
        and args.enable_group_smoothing
        and not 0.0 <= float(args.smoothing_strength) <= 1.0
    ):
        raise ValueError(
            "--smoothing_strength must be in [0, 1]"
        )

    if (
        args.method_version == "v4.5"
        and args.enable_group_smoothing
        and args.search_smoothing_strength
    ):
        choices = parse_float_choices(
            args.smoothing_strength_choices
        )

        if any(choice < 0.0 or choice > 1.0 for choice in choices):
            raise ValueError(
                "--smoothing_strength_choices must be in [0, 1]"
            )

    if not (
        0
        < args.min_module_rank
        <= args.min_avg_rank
        <= args.max_avg_rank
        <= args.max_module_rank
    ):
        raise ValueError(
            "Require 0 < min_module_rank "
            "<= min_avg_rank "
            "<= max_avg_rank "
            "<= max_module_rank"
        )

    if not 0 < args.inner_dev_fraction < 0.5:
        raise ValueError(
            "--inner_dev_fraction must be in (0, .5)"
        )

    if (
        args.param_penalty_weight < 0
        or args.reference_avg_rank <= 0
        or args.n_trials <= 0
    ):
        raise ValueError(
            "invalid penalty/reference rank/n_trials"
        )

    if args.multi_objective and args.enable_pruning:
        print(
            "[Warning] --multi_objective and --enable_pruning were both "
            "set; pruning will be disabled for this run (Optuna pruners "
            "require a single scalar objective)."
        )

    args.label_smoothing = (
        0.0
        if args.task_name in NO_SMOOTHING
        else 0.1
    )

    if args.bo_steps is None:
        args.bo_steps = TASK_BO_STEPS[
            args.task_name
        ]

    Path(args.output_dir).mkdir(
        parents=True,
        exist_ok=True,
    )

    seed_all(args.seed)

    device = torch.device(
        "cuda"
        if args.use_gpu
        and torch.cuda.is_available()
        else "cpu"
    )

    targets = target_suffixes(args.model_name)

    print("=" * 88)
    print(f"🚩 Act-LoRA-BO-NAS {args.method_version} MAIN METHOD")
    print(
        "[Mode] BO selects total LoRA capacity; "
        "Fisher selects module-wise rank allocation"
    )

    if args.method_version == "v4.5" and args.enable_group_smoothing:
        print(
            "[v4.5] optional layer-group smoothing enabled; "
            f"beta={args.smoothing_strength}, "
            f"search_beta={args.search_smoothing_strength}, "
            f"groups={args.smoothing_groups}"
        )

    if any(
        [
            args.enable_dynamic_range,
            args.multi_objective,
            args.enable_pruning,
            args.enable_warm_start,
            args.enable_fisher_prior_sampler,
        ]
    ):
        print(
            "[v4.6] search-procedure upgrades enabled: "
            f"dynamic_range={args.enable_dynamic_range}, "
            f"multi_objective={args.multi_objective}, "
            f"pruning={args.enable_pruning and not args.multi_objective}, "
            f"warm_start={args.enable_warm_start}, "
            f"fisher_prior_sampler={args.enable_fisher_prior_sampler}"
        )

    if any(
        [
            args.enable_score_shrinkage,
            args.enable_adaptive_curvature,
            args.enable_redundancy_aware_allocation,
        ]
    ):
        print(
            "[v4.7] own mechanisms enabled: "
            f"score_shrinkage={args.enable_score_shrinkage}, "
            f"adaptive_curvature={args.enable_adaptive_curvature}, "
            f"redundancy_aware_allocation="
            f"{args.enable_redundancy_aware_allocation}"
        )

    print(
        "[Validation] BO inner-dev only; "
        "official GLUE validation once after final training"
    )
    print(
        f"[Task] {args.task_name}; "
        f"[Device] {device}; "
        f"[Avg rank search] "
        f"[{args.min_avg_rank},{args.max_avg_rank}]"
    )
    print("=" * 88)

    script_start_time = time.perf_counter()

    tokenizer, train_full, official_dev = prepare_data(
        args
    )

    train_inner, dev_inner = inner_split(
        train_full,
        args,
    )

    fisher_phase_start_time = time.perf_counter()

    stats, costs, diagnostic = FisherMeasurer(
        args,
        train_inner,
        device,
        targets,
    ).measure()

    fisher_phase_seconds = time.perf_counter() - fisher_phase_start_time
    print(f"\n⏱️  [Phase 0 timing] {fisher_phase_seconds:.1f}s wall-clock")

    # v4.7 (A): empirical-Bayes shrinkage of Fisher scores toward the grand
    # mean, weighted by each module's own estimation uncertainty. Runs
    # before everything downstream (dynamic range, allocator) so every
    # consumer of `stats[...].score` sees the same (possibly shrunk) value.
    stats, shrinkage_info = shrink_fisher_scores(
        stats,
        enable=args.enable_score_shrinkage,
        tau=args.shrinkage_tau,
    )

    # v4.6 (1): let the Fisher-score spread rescale the avg_rank search
    # range before BO starts. Original bounds are preserved in the log.
    dynamic_min, dynamic_max, dynamic_range_info = adjust_avg_rank_range(
        args, stats
    )
    args.min_avg_rank, args.max_avg_rank = dynamic_min, dynamic_max

    fisher_cv = float(dynamic_range_info["fisher_spread"]["cv"])

    # v4.7 (C): task-difficulty-adaptive utility curvature for the
    # allocator, informed by the same CV signal plus how much inner-train
    # data this task actually has.
    utility_gamma, curvature_info = compute_utility_gamma(
        fisher_cv,
        len(train_inner),
        args,
    )

    # v4.7 (B): pairwise module redundancy computed during the Fisher probe
    # (see FisherMeasurer.compute_redundancy_matrix), reused here for the
    # redundancy-aware allocator if enabled.
    redundancy = diagnostic.get("module_redundancy")

    reference_budget = budget_from_avg(
        costs,
        args.reference_avg_rank,
    )

    dump(
        Path(args.output_dir)
        / "fisher_measurement.json",
        {
            "method": method_name,
            "args": vars(args),
            "fisher_diagnostic": diagnostic,
            "dynamic_avg_rank_range": dynamic_range_info,
            "score_shrinkage": shrinkage_info,
            "adaptive_curvature": curvature_info,
            "reference_avg_rank": args.reference_avg_rank,
            "reference_lora_only_budget": reference_budget,
            "module_stats": {
                name: asdict(stat)
                for name, stat in stats.items()
            },
        },
    )

    phase1_start_time = time.perf_counter()

    selected, allocation, history = MainBOSearch(
        args,
        tokenizer,
        train_inner,
        dev_inner,
        device,
        targets,
        stats,
        costs,
        fisher_cv=fisher_cv,
        redundancy=redundancy,
        utility_gamma=utility_gamma,
    ).run()

    phase1_seconds = time.perf_counter() - phase1_start_time

    dump(
        Path(args.output_dir)
        / "bo_search_results.json",
        {
            "method": method_name,
            "selection_objective": (
                "multi_objective_pareto"
                if args.multi_objective
                else (
                    "inner_dev_metric - param_penalty_weight * "
                    "max(0, (lora_only_params - reference_lora_only_budget) / "
                    "reference_lora_only_budget)"
                )
            ),
            "reference_avg_rank": args.reference_avg_rank,
            "reference_lora_only_budget": reference_budget,
            "dynamic_avg_rank_range": dynamic_range_info,
            "selected_candidate": selected,
            "selected_allocation": asdict(allocation),
            "selected_group_smoothing": selected.get("group_smoothing"),
            "timing": {
                "phase0_fisher_probe_seconds": float(fisher_phase_seconds),
                "phase1_bo_search_seconds": float(phase1_seconds),
            },
            "history": history,
            "args": vars(args),
        },
    )

    # v4.6 (5): persist this task's best config for future cross-task
    # warm-starts, regardless of whether warm-start was used this run (so
    # the very first task run still seeds later ones).
    save_warm_start_record(
        Path(args.warm_start_history_path),
        args.task_name,
        selected,
        args,
    )

    phase2_start_time = time.perf_counter()

    (
        metrics,
        verification,
        trainable_before,
        trainable_after,
    ) = final_train(
        args,
        tokenizer,
        train_full,
        official_dev,
        device,
        targets,
        allocation,
        selected["best_hyperparams"],
    )

    phase2_seconds = time.perf_counter() - phase2_start_time
    total_seconds = time.perf_counter() - script_start_time

    timing_summary = {
        "phase0_fisher_probe_seconds": float(fisher_phase_seconds),
        "phase1_bo_search_seconds": float(phase1_seconds),
        "phase2_final_train_seconds": float(phase2_seconds),
        "total_seconds": float(total_seconds),
    }

    print(
        f"\n⏱️  [Total timing] Phase0={fisher_phase_seconds:.1f}s, "
        f"Phase1={phase1_seconds:.1f}s, Phase2={phase2_seconds:.1f}s, "
        f"Total={total_seconds:.1f}s "
        f"({total_seconds/60.0:.1f} min)"
    )

    _, metric_key = task_metric(args.task_name)

    final_score = float(
        metrics.get(
            metric_key,
            metrics.get("eval_accuracy", 0.0),
        )
    )

    payload = {
        "task_name": args.task_name,
        "model_name": args.model_name,
        "method": method_name,
        "selection_objective": (
            "multi_objective_pareto"
            if args.multi_objective
            else (
                "inner_dev_metric - param_penalty_weight * "
                "max(0, (lora_only_params - reference_lora_only_budget) / "
                "reference_lora_only_budget)"
            )
        ),
        "final_eval_protocol": (
            "full GLUE train; official GLUE validation "
            "evaluated once after fixed epoch schedule"
        ),
        "final_eval_results": metrics,
        "final_metric_key": metric_key,
        "final_score": final_score,
        "selected_candidate": selected,
        "best_hyperparams": selected[
            "best_hyperparams"
        ],
        "fisher_allocation": asdict(allocation),
        "raw_fisher_allocation": {
            "rank_summary": selected.get("raw_rank_summary"),
            "lora_only_params": selected.get("raw_lora_only_params"),
        },
        "group_smoothing": selected.get("group_smoothing"),
        "dynamic_avg_rank_range": dynamic_range_info,
        "score_shrinkage": shrinkage_info,
        "adaptive_curvature": curvature_info,
        "redundancy_aware_allocation_enabled": (
            args.enable_redundancy_aware_allocation
        ),
        "phase3_rank_pattern_injected": True,
        "phase3_rank_pattern_summary": rank_summary(
            allocation.rank_pattern
        ),
        "phase3_rank_pattern": allocation.rank_pattern,
        "phase3_rank_verification": verification,
        "lora_only_params": verification[
            "lora_only_params"
        ],
        "all_trainable_before": trainable_before,
        "all_trainable_after": trainable_after,
        "reference_score": REFERENCE_SCORES.get(
            args.task_name
        ),
        "timing": timing_summary,
        "args": vars(args),
    }

    dump(
        Path(args.output_dir)
        / "final_results.json",
        payload,
    )

    print("\n" + "=" * 88)
    print(
        "📊 Final Benchmark Report "
        f"[{args.method_version} Fisher-Guided Budget-and-Allocation BO-NAS]"
    )
    print(
        f"Final score={final_score:.6f} "
        f"({metric_key})"
    )
    print(
        f"Selected avg rank="
        f"{selected['avg_rank']}; "
        f"LoRA-only params="
        f"{verification['lora_only_params']:,}"
    )
    print(
        f"Inner-dev={selected['inner_score']:.6f}; "
        f"compression fitness="
        f"{selected['fitness']:.6f}"
    )
    print(
        f"Rank allocation="
        f"{rank_summary(allocation.rank_pattern)}"
    )

    if selected.get("group_smoothing", {}).get("applied"):
        print(
            "Group smoothing="
            f"{selected['group_smoothing']['raw_rank_summary']} -> "
            f"{selected['group_smoothing']['smoothed_rank_summary']}"
        )
    print(
        f"Best hparams="
        f"{selected['best_hyperparams']}"
    )
    print(
        f"Selection mode="
        f"{selected.get('selection_mode', 'single_objective_fitness')}"
    )
    print(
        f"Saved: "
        f"{Path(args.output_dir) / 'final_results.json'}"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()