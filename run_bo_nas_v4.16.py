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

v4.14 extension (search-range fix, on top of v4.7/v4.12):
  * The BO learning-rate search range (previously hardcoded to
    1.5e-5..6.0e-5 for every task) is now configurable via
    --lr_search_min/--lr_search_max, so this specific hypothesis (search
    range too narrow vs. hand-tuned baselines) can actually be tested
    instead of only ever being discussed.
"""
from __future__ import annotations
import sys
sys.path.insert(0, "/home/m143140016/adalora/Act-LoRA-BO-NAS")
import patch_load_local_glue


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
        if os.environ.get("FULL_MODULE_SCOPE") == "1":
            return [
                "query_proj",
                "key_proj",
                "value_proj",
                "attention.output.dense",
                "intermediate.dense",
                "output.dense",
            ]
        return [
            "query_proj",
            "value_proj",
        ]

    if "deberta" in name:
        return ["in_proj", "pos_proj", "pos_q_proj"]

    return ["query", "key", "value", "output.dense", "intermediate.dense"] if os.environ.get("FULL_MODULE_SCOPE") == "1" else ["query", "value"]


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
        # Bug fix: without this, PEFT's save_pretrained() only persists the
        # LoRA A/B matrices, silently dropping the trained classifier head.
        # configure_head() sets classifier.* to requires_grad=True so it IS
        # trained in-memory (final_results.json scores, computed via
        # trainer.evaluate() before save_pretrained() is called, are NOT
        # affected by this), but any later reload of the saved checkpoint
        # (for inference, deployment, or reproducibility checks) would get
        # a randomly re-initialized classifier head instead of the trained
        # one. "modules_to_save" tells PEFT to save these modules in full.
        "modules_to_save": ["classifier"],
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
    head_lr_multiplier: float = 15.0,
    weight_decay: float = 0.01,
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
                "lr": learning_rate * float(head_lr_multiplier),
            },
        ],
        # v4.15: was hardcoded 0.01 for every task. Note this is the value
        # that actually matters -- Trainer is constructed with a custom
        # (optimizer, scheduler) tuple below, so TrainingArguments'
        # weight_decay field is never consulted; this AdamW call is the
        # real source of truth.
        weight_decay=float(weight_decay),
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
        import os as _os
        if _os.environ.get("DISABLE_FAMILY_GROUPING") == "1":
            return "__all__"
        for suffix in (
            "query_proj",
            "key_proj",
            "value_proj",
            "pos_query_proj",
        ):
            if name.endswith(suffix):
                return suffix
        # Distinguish FFN intermediate/output from attention output,
        # since all three end in bare '.dense' otherwise.
        if name.endswith("intermediate.dense"):
            return "intermediate.dense"
        if name.endswith("attention.output.dense"):
            return "attention.output.dense"
        if name.endswith("output.dense"):
            return "output.dense"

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

    def probe_model(
        self,
        model: nn.Module,
        names: Sequence[str],
        costs: Mapping[str, int],
        dataset: Dataset,
        n_probe_samples: int,
        probe_batch_size: int,
        confidence_lambda: float,
        label: str = "Phase 0",
    ) -> Tuple[Dict[str, FisherStat], Dict[str, Dict[str, float]], Dict[str, Any]]:
        """Run the Fisher probe on an already-built model (fresh & warmed-up,
        as in Phase 0, or already mid-trained, as in a v4.16 dynamic
        reallocation checkpoint) and return per-module stats, a redundancy
        matrix, and a diagnostic dict. This is the machinery that used to be
        inlined in measure(); factored out so a live Phase-2 model can be
        re-probed without duplicating the hook/backward logic.
        """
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

        probe = dataset.select(
            range(
                min(
                    int(n_probe_samples),
                    len(dataset),
                )
            )
        )

        was_training = model.training
        model.train()

        try:
            for batch_index, batch in enumerate(
                loader(
                    probe,
                    probe_batch_size,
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
                        f"  [Probe:{label}] batch {batch_index}: "
                        f"loss={float(outputs.loss.detach().cpu()):.4f}"
                    )

        finally:
            self.mask = None
            model.zero_grad(set_to_none=True)

            for hook in hooks:
                hook.remove()

            if not was_training:
                model.eval()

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

            lcb = mean - float(confidence_lambda) * standard_error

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

        redundancy = self.compute_redundancy_matrix(records)

        print(f"  [Probe:{label}] Fisher utility ranking:")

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
            "actual_target_modules": list(names),
            "module_costs": dict(costs),
            "probe_samples": len(probe),
            "confidence_lambda": confidence_lambda,
            "module_redundancy": redundancy,
        }

        return stats, redundancy, diagnostic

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

        use_dora_scoring = bool(getattr(args, "enable_dora_style_scoring", False))
        if use_dora_scoring:
            print(
                "\n[DoRA-style scoring] using actual weight-update "
                "contribution ratio instead of gradient-based Fisher probe"
            )
            stats = dora_style_scores(model, names, costs)
            diagnostic = {
                "actual_target_modules": list(names),
                "module_costs": dict(costs),
                "scoring_method": "dora_style_contribution_ratio",
                "warmup_steps": args.warmup_steps,
            }
        else:
            stats, redundancy, probe_diagnostic = self.probe_model(
                model,
                names,
                costs,
                dataset=self.train,
                n_probe_samples=args.n_probe_samples,
                probe_batch_size=args.probe_batch_size,
                confidence_lambda=args.confidence_lambda,
                label="Phase 0",
            )
            diagnostic = {
                **probe_diagnostic,
                "warmup_steps": args.warmup_steps,
            }

        del model
        clear_memory()
        return stats, costs, diagnostic


def filter_module_types(
    stats: Mapping[str, FisherStat],
    costs: Mapping[str, int],
    n_module_types: int,
) -> Tuple[Dict[str, FisherStat], Dict[str, int], Dict[str, Any]]:
    """Keep only the top-N module *types* (families) by aggregate Fisher
    utility, dropping entire families (e.g. all intermediate.dense modules
    across all layers) that contribute little overall. n_module_types=6
    (the max) keeps all families and is a no-op, preserving prior behavior.
    """
    family_groups: Dict[str, List[str]] = defaultdict(list)
    for name in stats:
        family_groups[FisherMeasurer.family(name)].append(name)

    family_medians = {
        fam: float(np.median([stats[n].score for n in members]))
        for fam, members in family_groups.items()
    }

    ranked_families = sorted(
        family_medians, key=lambda f: family_medians[f], reverse=True
    )
    kept_families = set(ranked_families[: max(1, int(n_module_types))])
    dropped_families = set(family_medians) - kept_families

    kept_stats = {
        name: stat
        for name, stat in stats.items()
        if FisherMeasurer.family(name) in kept_families
    }
    kept_costs = {
        name: cost
        for name, cost in costs.items()
        if name in kept_stats
    }

    info = {
        "family_medians": family_medians,
        "kept_families": sorted(kept_families),
        "dropped_families": sorted(dropped_families),
        "modules_before": len(stats),
        "modules_after": len(kept_stats),
    }
    print("\n[Module-type filter] kept=" + str(sorted(kept_families)) +
          " dropped=" + str(sorted(dropped_families)) +
          " (" + str(len(kept_stats)) + "/" + str(len(stats)) + " modules retained)")
    return kept_stats, kept_costs, info



class EMAFisherTracker:
    """Continuously updates an exponential-moving-average Fisher
    importance score for each LoRA module using every real Phase-2
    training step gradient (not a separate probe pass). Installed as
    persistent forward+backward hooks for the duration of one training
    segment, removed afterward. At a reallocation checkpoint, this
    tracker'''s accumulated scores are used directly instead of running
    a fresh, independent Fisher probe -- this is the v4.17 continuous
    variant of the v4.16 discrete-checkpoint reallocation.
    """

    def __init__(self, model, names, beta):
        self.names = list(names)
        self.beta = float(beta)
        self.ema_log_scores = {name: None for name in self.names}
        self.mask = None
        self._hooks = []
        modules_by_name = {canonical(n): m for n, m in model.named_modules()}
        for name in self.names:
            module = modules_by_name[name]
            self._hooks.append(
                module.register_forward_hook(self._make_hook(name))
            )

    def _make_hook(self, key):
        def hook(_module, inputs, output):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            y = output[0] if isinstance(output, tuple) else output
            if not isinstance(y, torch.Tensor) or not y.requires_grad:
                return
            x_energy = inputs[0].detach().float().square().mean()

            def grad_hook(gradient, x_energy=x_energy, key=key):
                value = float(
                    (x_energy * gradient.detach().float().square().mean())
                    .detach().cpu()
                )
                if not math.isfinite(value):
                    return
                log_value = math.log(value + EPS)
                if self.ema_log_scores[key] is None:
                    self.ema_log_scores[key] = log_value
                else:
                    self.ema_log_scores[key] = (
                        self.beta * self.ema_log_scores[key]
                        + (1.0 - self.beta) * log_value
                    )
            y.register_hook(grad_hook)
        return hook

    def set_mask(self, mask):
        self.mask = mask

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def has_scores(self):
        return any(v is not None for v in self.ema_log_scores.values())

    def to_stats(self, costs):
        lcbs = {
            name: (val if val is not None else 0.0)
            for name, val in self.ema_log_scores.items()
        }
        scores = FisherMeasurer.balanced_scores(lcbs)
        return {
            name: FisherStat(
                module_name=name,
                per_rank_cost=costs[name],
                fisher_values=[],
                log_fisher_mean=lcbs[name],
                log_fisher_se=0.0,
                lcb=lcbs[name],
                score=scores[name],
                raw_score=scores[name],
            )
            for name in self.names
        }


def budget_at_step(
    step: int,
    total_steps: int,
    initial_budget: int,
    target_budget: int,
    ti_fraction: float = 0.1,
    tf_fraction: float = 0.2,
) -> int:
    """AdaLoRA's own global budget scheduler (Appendix A): warm up at
    initial_budget for the first ti_fraction of training, then a cubic
    decay down to target_budget by (1 - tf_fraction) of training, then
    hold at target_budget for the final tf_fraction (final fine-tuning
    with the settled rank distribution).
    """
    ti = int(total_steps * ti_fraction)
    tf = int(total_steps * tf_fraction)
    decay_end = total_steps - tf

    if step < ti:
        return int(initial_budget)
    if step >= decay_end:
        return int(target_budget)

    progress = (step - ti) / max(1, (decay_end - ti))
    remaining_fraction = (1.0 - progress) ** 3
    budget = target_budget + (initial_budget - target_budget) * remaining_fraction
    return int(round(budget))


def compute_random_dimension_importance(
    wrappers: Mapping[str, "MaskedLoraLinear"],
    ema_state: Dict[str, torch.Tensor],
    beta: float = 0.9,
) -> Dict[str, torch.Tensor]:
    """Ablation control: same interface as compute_fisher_dimension_importance,
    but assigns each rank dimension a uniformly random score instead of a
    gradient-based Fisher score. Used to isolate whether the Fisher signal
    itself -- not just the dynamic-pruning framework, budget schedule, or
    search over other hyperparameters -- is responsible for the observed
    results. No EMA smoothing is meaningful for pure noise, but ema_state
    is kept and updated the same way for a fair comparison (same code
    path, same call signature, same random draw distribution regenerated
    each call).
    """
    with torch.no_grad():
        for name, wrapper in wrappers.items():
            adapter = next(iter(wrapper.wrapped.lora_A.keys()))
            a_weight = wrapper.wrapped.lora_A[adapter].weight
            rank = a_weight.shape[0]

            current = torch.rand(rank, device=a_weight.device)

            if name not in ema_state:
                ema_state[name] = current.clone()
            else:
                ema_state[name] = beta * ema_state[name] + (1.0 - beta) * current

    return {name: scores.clone() for name, scores in ema_state.items()}


def compute_fisher_dimension_importance(
    wrappers: Mapping[str, "MaskedLoraLinear"],
    ema_state: Dict[str, torch.Tensor],
    beta: float = 0.9,
) -> Dict[str, torch.Tensor]:
    """Per-dimension Fisher-style importance: for each rank dimension,
    accumulate an EMA of (grad_A_row^2 + grad_B_col^2) using the real
    gradients from the current training step's backward() pass. This is
    the dynamic-pruning-loop analogue of the project's original Fisher
    probe idea (sensitivity to loss, not just learned weight magnitude),
    reading .grad directly instead of running a separate forward/backward
    probe pass. Must be called AFTER loss.backward() and BEFORE
    optimizer.zero_grad(). Masked-out (mask=0) dimensions receive no
    gradient (their contribution is multiplied by 0 in forward), so their
    EMA naturally freezes at whatever it was when they were last active.
    """
    with torch.no_grad():
        for name, wrapper in wrappers.items():
            adapter = next(iter(wrapper.wrapped.lora_A.keys()))
            a_weight = wrapper.wrapped.lora_A[adapter].weight
            b_weight = wrapper.wrapped.lora_B[adapter].weight
            rank = a_weight.shape[0]

            if a_weight.grad is None or b_weight.grad is None:
                continue

            a_grad_sq = a_weight.grad.pow(2).sum(dim=1)
            b_grad_sq = b_weight.grad.pow(2).sum(dim=0)
            current = a_grad_sq + b_grad_sq

            if name not in ema_state:
                ema_state[name] = current.clone()
            else:
                ema_state[name] = beta * ema_state[name] + (1.0 - beta) * current

    return {name: scores.clone() for name, scores in ema_state.items()}


def compute_dimension_importance(
    wrappers: Mapping[str, "MaskedLoraLinear"],
) -> Dict[str, torch.Tensor]:
    """For every wrapped module, score each rank dimension by the L2 norm
    of its contribution to DeltaW = B @ A (i.e. norm of B's column i times
    A's row i). This is a simple, training-signal-free importance proxy:
    dimensions the model has learned large weights for are assumed more
    important than ones that stayed near their (small, random-init)
    starting values.
    """
    importance: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, wrapper in wrappers.items():
            adapter = next(iter(wrapper.wrapped.lora_A.keys()))
            a_weight = wrapper.wrapped.lora_A[adapter].weight
            b_weight = wrapper.wrapped.lora_B[adapter].weight
            rank = a_weight.shape[0]
            scores = torch.zeros(rank)
            for i in range(rank):
                a_row_norm = a_weight[i, :].norm(p=2)
                b_col_norm = b_weight[:, i].norm(p=2)
                scores[i] = (a_row_norm * b_col_norm).cpu()
            importance[name] = scores
    return importance


def apply_global_budget_mask(
    wrappers: Mapping[str, "MaskedLoraLinear"],
    importance: Mapping[str, torch.Tensor],
    target_total_units: int,
) -> Dict[str, Any]:
    """Given a per-dimension importance score for every wrapped module,
    keep the target_total_units globally highest-scoring dimensions
    active (mask=1) across ALL modules combined, and mask the rest to 0.
    This is a global (not per-module) top-k selection, matching AdaLoRA's
    own design: some modules may end up with all dimensions kept, others
    with very few, depending on where the important signal concentrates.
    """
    all_scores = []
    for name, scores in importance.items():
        for i in range(scores.shape[0]):
            all_scores.append((float(scores[i]), name, i))

    all_scores.sort(key=lambda item: item[0], reverse=True)
    keep_set = set((name, i) for _, name, i in all_scores[:target_total_units])

    per_module_kept: Dict[str, int] = defaultdict(int)
    with torch.no_grad():
        for name, wrapper in wrappers.items():
            rank = wrapper.mask.shape[0]
            new_mask = torch.zeros(rank)
            for i in range(rank):
                if (name, i) in keep_set:
                    new_mask[i] = 1.0
                    per_module_kept[name] += 1
            wrapper.mask.copy_(new_mask)

    return {
        "target_total_units": int(target_total_units),
        "actual_total_kept": int(sum(per_module_kept.values())),
        "per_module_kept": dict(per_module_kept),
    }


class MaskedLoraLinear(nn.Module):
    """Wraps a PEFT LoRA Linear layer, inserting a learnable/adjustable
    per-rank-dimension mask between A and B: result += B(mask * A(x)) *
    scaling. The mask starts all-ones (a no-op, identical to standard
    LoRA) and is externally set to 0/1 by the dynamic pruning schedule
    during Phase 2 training.
    """

    def __init__(self, lora_linear_module):
        super().__init__()
        self.wrapped = lora_linear_module
        adapter = next(iter(self.wrapped.lora_A.keys()))
        rank = self.wrapped.lora_A[adapter].out_features
        device = next(self.wrapped.parameters()).device
        self.register_buffer("mask", torch.ones(rank, device=device))

    def forward(self, x):
        previous_dtype = x.dtype
        result = self.wrapped._linear(x)
        for active_adapter in self.wrapped.active_adapters:
            if active_adapter not in self.wrapped.lora_A.keys():
                continue
            lora_A = self.wrapped.lora_A[active_adapter]
            lora_B = self.wrapped.lora_B[active_adapter]
            dropout = self.wrapped.lora_dropout[active_adapter]
            scaling = self.wrapped.scaling[active_adapter]
            x_cast = x.to(lora_A.weight.dtype)
            a_out = lora_A(dropout(x_cast))
            masked = a_out * self.mask.to(a_out.dtype)
            result = result + lora_B(masked) * scaling
        return result.to(previous_dtype)


def wrap_model_with_masked_lora(model: nn.Module) -> Dict[str, "MaskedLoraLinear"]:
    """Walk the model, replacing every PEFT LoRA Linear leaf module with a
    MaskedLoraLinear wrapper (in place, via setattr on the parent module).
    Returns a dict mapping canonical module name -> wrapper, for later
    mask updates.
    """
    wrappers: Dict[str, MaskedLoraLinear] = {}
    for raw_name, module in list(model.named_modules()):
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        if isinstance(module, MaskedLoraLinear):
            continue
        parent_name, _, child_name = raw_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapper = MaskedLoraLinear(module)
        setattr(parent, child_name, wrapper)
        wrappers[canonical(raw_name)] = wrapper
    return wrappers


def dora_style_scores(
    model: nn.Module,
    names: Sequence[str],
    costs: Mapping[str, int],
) -> Dict[str, FisherStat]:
    """Compute per-module importance using DoRA's own importance metric
    (Mao et al., ACL 2024): for each module's LoRA update DeltaW = B @ A,
    score_i is the fraction of DeltaW's Frobenius norm contributed by the
    i-th rank component, averaged over all currently-active rank
    components. This measures *how much of what has actually been
    learned* lives in this module, rather than a pre-training gradient
    sensitivity estimate -- it requires the module to already have a
    non-trivial B (so it must be called on an already warmed-up model,
    never on a freshly-initialized one where B=0 makes DeltaW=0).
    """
    modules_by_name = {
        canonical(name): module
        for name, module in model.named_modules()
    }
    raw_scores: Dict[str, float] = {}
    with torch.no_grad():
        for name in names:
            module = modules_by_name[name]
            a_weight, b_weight = lora_weights(module)
            delta_w = b_weight.detach().float() @ a_weight.detach().float()
            norm_w = delta_w.norm(p="fro") + EPS
            rank = a_weight.shape[0]
            per_rank_norms = []
            for i in range(rank):
                contribution = torch.outer(b_weight[:, i], a_weight[i, :])
                per_rank_norms.append(float(contribution.norm(p="fro")))
            mean_contribution_ratio = float(
                np.mean(per_rank_norms) / float(norm_w.cpu())
            )
            raw_scores[name] = max(mean_contribution_ratio, EPS)

    lcbs = {name: math.log(raw_scores[name] + EPS) for name in names}
    scores = FisherMeasurer.balanced_scores(lcbs)

    return {
        name: FisherStat(
            module_name=name,
            per_rank_cost=costs[name],
            fisher_values=[raw_scores[name]],
            log_fisher_mean=lcbs[name],
            log_fisher_se=0.0,
            lcb=lcbs[name],
            score=scores[name],
            raw_score=scores[name],
        )
        for name in names
    }


def shrink_fisher_scores(
    stats: Mapping[str, FisherStat],
    enable: bool,
    tau: Optional[float] = None,
) -> Tuple[Dict[str, FisherStat], Dict[str, Any]]:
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


def compute_fisher_spread(stats: Mapping[str, FisherStat]) -> Dict[str, float]:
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
    reference_cv = 0.30
    sensitivity = float(getattr(args, "dynamic_range_sensitivity", 1.0))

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


def compute_utility_gamma(
    cv: float,
    data_size: int,
    args: argparse.Namespace,
) -> Tuple[float, Dict[str, Any]]:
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


def allocate_redundancy_aware(
    stats: Mapping[str, FisherStat],
    costs: Mapping[str, int],
    budget: int,
    min_rank: int,
    max_rank: int,
    redundancy: Mapping[str, Mapping[str, float]],
    redundancy_strength: float,
    utility_gamma: float = 1.0,
) -> Allocation:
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
    gamma = float(utility_gamma)

    def marginal_gain(name: str) -> float:
        if rank[name] >= max_rank:
            return -math.inf

        score = max(float(stats[name].score), 1e-8)
        base_gain = score * (
            (math.log1p(rank[name] + 1) ** gamma)
            - (math.log1p(rank[name]) ** gamma)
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
            utility_gamma=utility_gamma,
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
# v4.16: dynamic mid-training reallocation
# ---------------------------------------------------------------------------
#
# Everything above this point (Fisher probe, BO, allocate/allocate_exact/
# allocate_redundancy_aware) decides a rank_pattern ONCE, before Phase 2
# training starts, and that pattern is frozen for the rest of training. This
# is the "offline NAS" design the whole v4.4-v4.15 line shares with plain
# LoRA. AdaLoRA and DoRA instead re-evaluate importance *during* training and
# reallocate rank on the fly. The ablations run so far (uniform-vs-Fisher
# allocation, fixed-vs-free budget, head_lr, weight_decay, the LR-range fix)
# have progressively ruled out "the offline search is mis-configured" as the
# explanation for the remaining gap to DoRA -- what's left untested is
# whether the offline-vs-online distinction itself is the bottleneck.
#
# This section makes rank_pattern adjustable mid-training: at one or more
# checkpoints during Phase 2, the partially-trained model is re-probed with
# the same Fisher machinery used in Phase 0 (via FisherMeasurer.probe_model),
# a new rank_pattern is computed at the SAME total parameter budget (so this
# is reallocation, not growth), and the model's LoRA A/B matrices are
# "transplanted" into a freshly-shaped model: growing modules get new rows
# initialized the same way fresh LoRA rows are; shrinking modules keep the
# rows/columns carrying the most learned signal (largest L2 norm) rather
# than being truncated arbitrarily. Training then continues in the new
# model with a fresh optimizer (mid-training reshaping invalidates old
# Adam moment estimates for the changed parameters) and a schedule that
# still decays smoothly to 0 by the original total step count.
#
# This is opt-in (--enable_dynamic_reallocation) and only touches Phase 2
# (final_train); Phase 0/1 (Fisher probe, BO) are completely unaffected,
# and with the flag off, final_train() behaves exactly as in v4.15.


def transplant_lora_weights(
    old_model: nn.Module,
    new_model: nn.Module,
    old_pattern: Mapping[str, int],
    new_pattern: Mapping[str, int],
) -> Dict[str, Any]:
    """Copy LoRA A/B weights from old_model into new_model module-by-module,
    handling rank changes:

    - Unchanged modules: copy straight across.
    - Growing modules (new_r > old_r): keep all old rows/columns, and
      initialize the new ones the same way PEFT initializes a fresh LoRA
      adapter (A: small random values via the same kaiming-uniform PEFT
      uses; B: zeros, so the added capacity starts as a no-op and the
      module's existing behavior is undisturbed at the moment of the swap).
    - Shrinking modules (new_r < old_r): keep the new_r rows/columns of A
      (and matching columns of B) with the largest L2 norm, on the
      assumption that a row's magnitude after training is a reasonable
      proxy for how much it has come to matter -- the same heuristic
      structured-pruning literature commonly uses when there's no
      orthogonal (SVD) basis to fall back on, which plain LoRA doesn't have.

    Returns a diagnostic dict summarizing what happened per module.
    """
    old_modules = {
        canonical(name): module
        for name, module in old_model.named_modules()
        if hasattr(module, "lora_A") and hasattr(module, "lora_B")
    }
    new_modules = {
        canonical(name): module
        for name, module in new_model.named_modules()
        if hasattr(module, "lora_A") and hasattr(module, "lora_B")
    }

    report: Dict[str, Any] = {}

    with torch.no_grad():
        for name in sorted(new_pattern):
            if name not in old_modules or name not in new_modules:
                report[name] = {"status": "skipped (module not found)"}
                continue

            old_module = old_modules[name]
            new_module = new_modules[name]

            old_a, old_b = lora_weights(old_module)
            new_a, new_b = lora_weights(new_module)

            old_r = int(old_pattern.get(name, old_a.shape[0]))
            new_r = int(new_pattern[name])

            # PEFT's own default LoRA init: A ~ kaiming_uniform, B = zeros.
            # Re-run it on the full new tensors first so any freshly grown
            # rows already have sane values, then overwrite with transplanted
            # rows below.
            nn.init.kaiming_uniform_(new_a, a=math.sqrt(5))
            nn.init.zeros_(new_b)

            if new_r >= old_r:
                new_a[:old_r, :].copy_(old_a)
                new_b[:, :old_r].copy_(old_b)
                report[name] = {
                    "status": "grown",
                    "old_rank": old_r,
                    "new_rank": new_r,
                    "kept_rows": old_r,
                    "new_rows_initialized": new_r - old_r,
                }
            else:
                # Shrinking: keep the new_r rows of A (by L2 norm, row-wise)
                # that carry the most learned signal, and the matching
                # columns of B.
                row_norms = old_a.norm(dim=1)
                keep_idx = torch.topk(
                    row_norms, k=new_r, largest=True
                ).indices
                keep_idx, _ = torch.sort(keep_idx)

                new_a.copy_(old_a[keep_idx, :])
                new_b.copy_(old_b[:, keep_idx])

                report[name] = {
                    "status": "shrunk",
                    "old_rank": old_r,
                    "new_rank": new_r,
                    "kept_row_indices": keep_idx.tolist(),
                    "dropped_rows": old_r - new_r,
                }

    return report


def select_reallocation_rows_by_norm(
    row_norms: Sequence[float],
    keep_count: int,
) -> List[int]:
    """Pure-Python/algorithmic core of the shrink-side selection in
    transplant_lora_weights, factored out so it's testable without torch:
    given each row's L2 norm, return the indices of the `keep_count` largest,
    in their original (ascending index) order.
    """
    if keep_count >= len(row_norms):
        return list(range(len(row_norms)))

    order = sorted(
        range(len(row_norms)),
        key=lambda i: row_norms[i],
        reverse=True,
    )[:keep_count]

    return sorted(order)


def parse_reallocation_checkpoints(spec: str) -> List[float]:
    """Parse '--reallocation_checkpoints 0.3,0.6' into [0.3, 0.6], validating
    each value is a fraction of total training strictly between 0 and 1.
    """
    fractions: List[float] = []

    for part in str(spec).split(","):
        part = part.strip()

        if not part:
            continue

        value = float(part)

        if not (0.0 < value < 1.0):
            raise ValueError(
                f"--reallocation_checkpoints values must be in (0, 1), got {value}"
            )

        fractions.append(value)

    return sorted(set(fractions))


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


class FisherPriorTPESampler(BaseSampler):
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


def select_from_pareto(
    pareto_records: Sequence[Dict[str, Any]],
    reference_budget: int,
    param_penalty_weight: float,
) -> Dict[str, Any]:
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
            # v4.14: learning-rate search range is now configurable
            # (--lr_search_min/--lr_search_max) instead of hardcoded, so the
            # "search range too narrow vs. hand-tuned baselines" hypothesis
            # can actually be tested rather than only discussed.
            "learning_rate": trial.suggest_float(
                "learning_rate",
                float(getattr(self.args, "lr_search_min", 1.5e-5)),
                float(getattr(self.args, "lr_search_max", 6.0e-5)),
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

        if getattr(self.args, "search_head_lr_multiplier", False):
            config["head_lr_multiplier"] = trial.suggest_float(
                "head_lr_multiplier",
                1.0,
                15.0,
                log=True,
            )
        else:
            config["head_lr_multiplier"] = float(
                getattr(self.args, "head_lr_multiplier", 15.0)
            )

        # v4.15: weight_decay was hardcoded to 0.01 for every task. Now
        # configurable / optionally BO-searchable, same pattern as
        # head_lr_multiplier -- a fixed regularization strength is not
        # necessarily right for every task size.
        if getattr(self.args, "search_weight_decay", False):
            config["weight_decay"] = trial.suggest_float(
                "weight_decay",
                0.0,
                0.3,
                log=False,
            )
        else:
            config["weight_decay"] = float(
                getattr(self.args, "weight_decay", 0.01)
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
                head_lr_multiplier=config.get(
                    "head_lr_multiplier",
                    self.args.head_lr_multiplier,
                ),
                weight_decay=config.get(
                    "weight_decay",
                    getattr(self.args, "weight_decay", 0.01),
                ),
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
                return inner_score, float(allocation.budget_used_params)

            return fitness

        except optuna.TrialPruned:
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
            f"multi_objective={self.multi_objective}; "
            f"lr_search_range="
            f"[{getattr(self.args, 'lr_search_min', 1.5e-5):.2e},"
            f"{getattr(self.args, 'lr_search_max', 6.0e-5):.2e}]"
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
            "head_lr_multiplier": float(
                best.params.get(
                    "head_lr_multiplier",
                    getattr(self.args, "head_lr_multiplier", 15.0),
                )
            ),
            "weight_decay": float(
                best.params.get(
                    "weight_decay",
                    getattr(self.args, "weight_decay", 0.01),
                )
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
            "head_lr_multiplier": float(
                chosen_config.get(
                    "head_lr_multiplier",
                    getattr(self.args, "head_lr_multiplier", 15.0),
                )
            ),
            "weight_decay": float(
                chosen_config.get(
                    "weight_decay",
                    getattr(self.args, "weight_decay", 0.01),
                )
            ),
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
    stats: Optional[Mapping[str, FisherStat]] = None,
    costs: Optional[Mapping[str, int]] = None,
    redundancy: Optional[Mapping[str, Mapping[str, float]]] = None,
    utility_gamma: float = 1.0,
) -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
    int,
    int,
    List[Dict[str, Any]],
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

    # v4.16: dynamic mid-training reallocation. Only active when explicitly
    # enabled AND the caller supplied Fisher stats/costs to re-probe with;
    # otherwise this degrades to a single segment covering all of
    # total_steps, which is exactly the v4.15 code path.
    enable_realloc = (
        bool(getattr(args, "enable_dynamic_reallocation", False))
        and stats is not None
        and costs is not None
    )

    if enable_realloc:
        checkpoint_fractions = parse_reallocation_checkpoints(
            getattr(args, "reallocation_checkpoints", "0.3,0.6")
        )
        checkpoint_steps = sorted(
            {
                max(1, min(total_steps - 1, int(round(fraction * total_steps))))
                for fraction in checkpoint_fractions
            }
        )
        print(
            f"  [v4.16] dynamic reallocation enabled at steps "
            f"{checkpoint_steps} (of {total_steps} total)"
        )
    else:
        checkpoint_steps = []

    segment_end_steps = checkpoint_steps + [total_steps]

    current_pattern: Dict[str, int] = dict(allocation.rank_pattern)
    current_stats = dict(stats) if stats is not None else None
    reallocation_log: List[Dict[str, Any]] = []

    optimizer = make_optimizer(
        model,
        float(hyperparameters["learning_rate"]),
        head_lr_multiplier=float(
            hyperparameters.get("head_lr_multiplier", 15.0)
        ),
        weight_decay=float(
            hyperparameters.get("weight_decay", 0.01)
        ),
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        max(
            1,
            int(total_steps * 0.06),
        ),
        total_steps,
    )

    completed_steps = 0
    metrics: Dict[str, Any] = {}

    print(
        f"  fixed epochs={epochs}, "
        f"steps={total_steps}; "
        f"official validation evaluated once "
        f"after training"
    )

    for segment_index, segment_end in enumerate(segment_end_steps, 1):
        segment_length = segment_end - completed_steps

        if segment_length <= 0:
            continue

        if enable_realloc:
            print(
                f"\n  ── Segment {segment_index}/{len(segment_end_steps)}: "
                f"steps {completed_steps}->{segment_end} "
                f"(rank_pattern unchanged this segment) ──"
            )

        training_args = TrainingArguments(
            output_dir=args.output_dir,
            max_steps=segment_length,
            num_train_epochs=1,
            per_device_train_batch_size=16,
            gradient_accumulation_steps=2,
            per_device_eval_batch_size=64,
            learning_rate=float(hyperparameters["learning_rate"]),
            logging_steps=200,
            save_strategy="no",
            evaluation_strategy="no",
            report_to="none",
            no_cuda=(device.type == "cpu"),
            lr_scheduler_type="cosine",
            warmup_ratio=0.0,
            weight_decay=0.01,
            max_grad_norm=1.0,
            dataloader_num_workers=0,
            label_smoothing_factor=args.label_smoothing,
            seed=args.seed,
            data_seed=args.seed,
        )

        use_ema = bool(getattr(args, "enable_ema_fisher_tracking", False))
        ema_tracker = None
        if use_ema:
            ema_tracker = EMAFisherTracker(
                model,
                sorted(current_pattern),
                beta=float(getattr(args, "ema_fisher_beta", 0.9)),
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

        trainer.train()
        if ema_tracker is not None:
            ema_tracker.remove()
        completed_steps = segment_end

        is_last_segment = segment_index == len(segment_end_steps)

        if is_last_segment:
            metrics = trainer.evaluate(
                official_dev,
                metric_key_prefix="eval",
            )

        del trainer

        if is_last_segment:
            break

        # --- Reallocation checkpoint: re-probe the live model, compute a
        # new rank_pattern at the SAME budget, transplant weights into a
        # freshly-shaped model, and continue with a fresh optimizer. ---
        print(
            f"\n  🔄 [v4.16] Reallocation checkpoint at step {completed_steps} "
            f"({completed_steps/total_steps*100:.0f}% of training)"
        )

        if use_ema and ema_tracker is not None and ema_tracker.has_scores():
            print(f"  [EMA] using continuously-accumulated Fisher scores "
                  f"instead of a fresh probe at step {completed_steps}")
            new_raw_stats = ema_tracker.to_stats(costs)
            new_redundancy = redundancy
        else:
            probe_names = sorted(current_pattern)
            probe_measurer = FisherMeasurer(args, train, device, targets)

            new_raw_stats, new_redundancy, _probe_diag = probe_measurer.probe_model(
                model,
                probe_names,
                costs,
                dataset=train,
                n_probe_samples=int(
                    getattr(args, "reallocation_probe_samples", 128)
                ),
                probe_batch_size=args.probe_batch_size,
                confidence_lambda=args.confidence_lambda,
                label=f"realloc@{completed_steps}",
            )

        # Reuse the same shrinkage setting as Phase 0, so a reallocation
        # checkpoint is exactly as (dis)trustful of noisy modules as the
        # initial allocation was, not a separate untested policy.
        new_stats, shrink_info = shrink_fisher_scores(
            new_raw_stats,
            enable=bool(getattr(args, "enable_score_shrinkage", False)),
            tau=getattr(args, "shrinkage_tau", None),
        )

        target_budget = pattern_lora_params(current_pattern, costs)

        new_allocation = allocate(
            new_stats,
            costs,
            target_budget,
            int(args.min_module_rank),
            int(args.max_module_rank),
            args,
            redundancy=(
                new_redundancy
                if not getattr(args, "reallocation_use_stale_redundancy", False)
                else redundancy
            ),
            utility_gamma=utility_gamma,
        )

        new_pattern = dict(new_allocation.rank_pattern)

        new_fallback_rank = int(
            round(np.mean(list(new_pattern.values())))
        )

        new_model = make_lora(
            args.model_name,
            args.task_name,
            targets,
            int(hyperparameters["lora_alpha"]),
            float(hyperparameters["lora_dropout"]),
            new_fallback_rank,
            new_pattern,
            args.local_files_only,
        )

        transplant_report = transplant_lora_weights(
            model,
            new_model,
            current_pattern,
            new_pattern,
        )

        new_model.to(device)

        new_verification = verify_pattern(
            new_model,
            new_pattern,
            f"realloc@{completed_steps}",
        )

        del model
        clear_memory()
        model = new_model

        optimizer = make_optimizer(
            model,
            float(hyperparameters["learning_rate"]),
            head_lr_multiplier=float(
                hyperparameters.get("head_lr_multiplier", 15.0)
            ),
            weight_decay=float(
                hyperparameters.get("weight_decay", 0.01)
            ),
        )

        remaining_steps = max(1, total_steps - completed_steps)

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            0,
            remaining_steps,
        )

        grown = sum(
            1 for r in transplant_report.values() if r.get("status") == "grown"
        )
        shrunk = sum(
            1 for r in transplant_report.values() if r.get("status") == "shrunk"
        )

        print(
            f"     rank_pattern: {rank_summary(current_pattern)} -> "
            f"{rank_summary(new_pattern)}"
        )
        print(
            f"     transplant: {grown} module(s) grown, "
            f"{shrunk} module(s) shrunk, "
            f"budget {pattern_lora_params(current_pattern, costs):,} -> "
            f"{new_verification['lora_only_params']:,}"
        )

        reallocation_log.append(
            {
                "checkpoint_step": completed_steps,
                "checkpoint_fraction": completed_steps / total_steps,
                "old_rank_pattern": dict(current_pattern),
                "new_rank_pattern": dict(new_pattern),
                "old_rank_summary": rank_summary(current_pattern),
                "new_rank_summary": rank_summary(new_pattern),
                "target_budget": int(target_budget),
                "achieved_budget": int(new_verification["lora_only_params"]),
                "modules_grown": grown,
                "modules_shrunk": shrunk,
                "score_shrinkage": shrink_info,
                "transplant_report": transplant_report,
            }
        )

        current_pattern = new_pattern
        current_stats = new_stats

    trainable_after, total_after = param_summary(
        model,
        "final after",
    )

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    del model
    clear_memory()

    if total_before != total_after:
        print(
            f"[Warning] total parameter count changed: "
            f"{total_before} -> {total_after}"
        )

    # Re-verify against the FINAL pattern used (may differ from the
    # allocation passed in, if reallocation happened) for the returned
    # `verification` payload used by callers (e.g. final_results.json).
    if enable_realloc and reallocation_log:
        verification = {
            "num_modules": len(current_pattern),
            "rank_pattern": dict(current_pattern),
            "rank_summary": rank_summary(current_pattern),
            "lora_only_params": reallocation_log[-1]["achieved_budget"],
        }

    return (
        metrics,
        verification,
        trainable_before,
        trainable_after,
        reallocation_log,
    )


def dynamic_pruning_train(
    args: argparse.Namespace,
    tokenizer: Any,
    train: Dataset,
    official_dev: Dataset,
    device: torch.device,
    targets: Sequence[str],
    initial_rank: int,
    target_avg_rank: int,
    hyperparameters: Mapping[str, Any],
    scoring_method: str = "fisher",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """v4.18 prototype: a genuine continuous dynamic-pruning training loop
    (as opposed to the discrete-checkpoint v4.16 mechanism), modeled on
    AdaLoRA's own design: every module starts at initial_rank (larger
    than the target), and every `mask_update_interval` steps during
    training, a global top-k selection (by learned-weight-norm
    importance) prunes the lowest-scoring dimensions across ALL modules
    combined, following a cubic budget-decay schedule from
    initial_rank*num_modules down to target_avg_rank*num_modules.
    Uses a hand-written training loop (not HF Trainer) so mask updates
    can be safely interleaved between optimizer steps.
    """
    print(
        "\n"
        + "=" * 88
        + "\n[v4.18] Dynamic pruning training (prototype)\n"
        + "=" * 88
    )

    seed_all(args.seed)
    _dp_start_time = time.perf_counter()

    model = make_lora(
        args.model_name,
        args.task_name,
        targets,
        int(hyperparameters["lora_alpha"]),
        float(hyperparameters["lora_dropout"]),
        int(initial_rank),
        None,
        args.local_files_only,
    ).to(device)

    names, costs = discover_modules(model, targets)
    wrappers = wrap_model_with_masked_lora(model)
    print(f"Wrapped {len(wrappers)} modules at initial_rank={initial_rank}")

    num_modules = len(wrappers)
    initial_total_units = initial_rank * num_modules
    target_total_units = target_avg_rank * num_modules

    if args.full_train_epochs is None:
        epochs = TASK_EPOCHS[args.task_name]
    else:
        epochs = int(args.full_train_epochs)
    total_steps = math.ceil(len(train) / 16) * epochs

    mask_update_interval = max(1, int(getattr(args, "mask_update_interval", 20)))

    print(
        f"total_steps={total_steps}, initial_units={initial_total_units}, "
        f"target_units={target_total_units}, "
        f"mask_update_interval={mask_update_interval}"
    )

    optimizer = make_optimizer(
        model,
        float(hyperparameters["learning_rate"]),
        head_lr_multiplier=float(hyperparameters.get("head_lr_multiplier", 15.0)),
        weight_decay=float(hyperparameters.get("weight_decay", 0.01)),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, max(1, int(total_steps * 0.06)), total_steps,
    )

    train_loader = loader(train, 16, True)
    train_iter = iter(train_loader)
    mask_update_log = []
    last_mask_result = None
    fisher_ema_state = {}
    model.train()
    for step in range(total_steps):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        inputs = tensor_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(**inputs)
        outputs.loss.backward()
        if scoring_method == "random":
            compute_random_dimension_importance(wrappers, fisher_ema_state, beta=0.9)
        else:
            compute_fisher_dimension_importance(wrappers, fisher_ema_state, beta=0.9)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0,
        )
        optimizer.step()
        scheduler.step()
        if (step + 1) % mask_update_interval == 0 or step == total_steps - 1:
            current_budget = budget_at_step(
                step, total_steps, initial_total_units, target_total_units,
            )
            importance = dict(fisher_ema_state)
            mask_result = apply_global_budget_mask(wrappers, importance, current_budget)
            last_mask_result = mask_result
            mask_update_log.append({"step": step, "budget": current_budget})
            if (step + 1) % (mask_update_interval * 5) == 0:
                print(f"  [step {step+1}/{total_steps}] budget={current_budget}, loss={float(outputs.loss):.4f}")

    model.eval()
    eval_loader = loader(official_dev, 64, False)
    compute_metrics = metric_fn(args.task_name)
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in eval_loader:
            inputs = tensor_batch(batch, device)
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            all_logits.append(outputs.logits.detach().cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    metrics = compute_metrics(EvalPrediction(predictions=logits, label_ids=labels))
    _dp_elapsed = time.perf_counter() - _dp_start_time
    print(f"  [Timing] dynamic_pruning_train total: {_dp_elapsed:.1f}s ({_dp_elapsed/60:.1f} min)")

    return model, {
        "names": names,
        "costs": costs,
        "wrappers": wrappers,
        "total_steps": total_steps,
        "initial_total_units": initial_total_units,
        "target_total_units": target_total_units,
        "metrics": metrics,
        "mask_update_log": mask_update_log,
        "final_rank_allocation": last_mask_result["per_module_kept"] if last_mask_result else {},
    }


def dynamic_pruning_bo_search_free(
    args: argparse.Namespace,
    tokenizer: Any,
    train_inner: Dataset,
    dev_inner: Dataset,
    train_full: Dataset,
    official_dev: Dataset,
    device: torch.device,
    targets: Sequence[str],
    n_trials: int = 10,
) -> Tuple[Dict[str, Any], Any]:
    """Variant of dynamic_pruning_bo_search with NO parameter penalty and
    a wide target_avg_rank search range (1-8), to see what budget BO
    naturally converges to when optimizing purely for score.
    """
    _, metric_key = task_metric(args.task_name)

    def objective(trial: optuna.Trial) -> float:
        target_avg_rank = trial.suggest_int("target_avg_rank", 1, 8)
        initial_rank = trial.suggest_int(
            "initial_rank", target_avg_rank + 1, target_avg_rank + 4
        )
        learning_rate = trial.suggest_float(
            "learning_rate", 1e-5, 5e-4, log=True
        )
        lora_alpha = trial.suggest_int("lora_alpha", 16, 32)
        lora_dropout = trial.suggest_float("lora_dropout", 0.05, 0.20)

        trial_args = argparse.Namespace(
            model_name=args.model_name,
            task_name=args.task_name,
            seed=args.seed,
            local_files_only=args.local_files_only,
            full_train_epochs=int(args.full_train_epochs),
            mask_update_interval=20,
        )
        hyperparameters = {
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "learning_rate": learning_rate,
            "head_lr_multiplier": 15.0,
            "weight_decay": 0.01,
        }
        shrunk_train_inner = train_inner.shuffle(seed=args.seed).select(
            range(min(len(train_inner), max(64, len(train_inner) // 4)))
        )
        model, result = dynamic_pruning_train(
            trial_args, tokenizer, shrunk_train_inner, dev_inner, device,
            targets, initial_rank, target_avg_rank, hyperparameters,
        )
        raw_score = float(result["metrics"].get(metric_key.replace("eval_", ""), -1.0))

        completed_scores = [
            t.value for t in trial.study.trials
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        ]
        if len(completed_scores) >= 3:
            median_so_far = float(np.median(completed_scores))
            spread = float(np.std(completed_scores)) + 1e-6
            if raw_score < median_so_far - 3 * spread:
                print(
                    f"  [Failure detected] raw_score={raw_score:.4f} is >3 std "
                    f"below median={median_so_far:.4f} -- applying penalty"
                )
                del model
                clear_memory()
                return raw_score - 1.0

        del model
        clear_memory()
        return raw_score  # NO param penalty applied

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial
    print(f"\n[Free-budget BO] best trial: {best.params}, score={best.value:.4f}")

    final_hyperparameters = {
        "lora_alpha": best.params["lora_alpha"],
        "lora_dropout": best.params["lora_dropout"],
        "learning_rate": best.params["learning_rate"],
        "head_lr_multiplier": 15.0,
        "weight_decay": 0.01,
    }
    final_args = argparse.Namespace(
        model_name=args.model_name,
        task_name=args.task_name,
        seed=args.seed,
        local_files_only=args.local_files_only,
        full_train_epochs=args.full_train_epochs,
        mask_update_interval=20,
    )
    model, result = dynamic_pruning_train(
        final_args, tokenizer, train_full, official_dev, device,
        targets, best.params["initial_rank"], best.params["target_avg_rank"],
        final_hyperparameters,
    )
    return best.params, result


def dynamic_pruning_bo_search_low_param(
    args: argparse.Namespace,
    tokenizer: Any,
    train_inner: Dataset,
    dev_inner: Dataset,
    train_full: Dataset,
    official_dev: Dataset,
    device: torch.device,
    targets: Sequence[str],
    n_trials: int = 10,
    scoring_method: str = "fisher",
) -> Tuple[Dict[str, Any], Any]:
    """Variant of dynamic_pruning_bo_search with reference_avg_rank=1
    (instead of 2), pushing BO to prefer an even smaller parameter
    budget than the DoRA-matched version, while still allowing it to
    pick a larger rank if the score gain justifies the penalty.
    """
    _, metric_key = task_metric(args.task_name)

    reference_avg_rank = 1
    param_penalty_weight = 0.1

    def objective(trial: optuna.Trial) -> float:
        target_avg_rank = trial.suggest_int("target_avg_rank", 1, 4)
        initial_rank = trial.suggest_int(
            "initial_rank", target_avg_rank + 1, target_avg_rank + 4
        )
        learning_rate = trial.suggest_float(
            "learning_rate", 1e-5, 5e-4, log=True
        )
        lora_alpha = trial.suggest_int("lora_alpha", 16, 32)
        lora_dropout = trial.suggest_float("lora_dropout", 0.05, 0.20)

        trial_args = argparse.Namespace(
            model_name=args.model_name,
            task_name=args.task_name,
            seed=args.seed,
            local_files_only=args.local_files_only,
            full_train_epochs=int(args.full_train_epochs),
            mask_update_interval=20,
        )
        hyperparameters = {
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "learning_rate": learning_rate,
            "head_lr_multiplier": 15.0,
            "weight_decay": 0.01,
        }
        shrunk_train_inner = train_inner.shuffle(seed=args.seed).select(
            range(min(len(train_inner), max(64, len(train_inner) // 4)))
        )
        model, result = dynamic_pruning_train(
            trial_args, tokenizer, shrunk_train_inner, dev_inner, device,
            targets, initial_rank, target_avg_rank, hyperparameters,
            scoring_method=scoring_method,
        )
        raw_score = float(result["metrics"].get(metric_key.replace("eval_", ""), -1.0))

        completed_scores = [
            t.value for t in trial.study.trials
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        ]
        if len(completed_scores) >= 3:
            median_so_far = float(np.median(completed_scores))
            spread = float(np.std(completed_scores)) + 1e-6
            if raw_score < median_so_far - 3 * spread:
                print(
                    f"  [Failure detected] raw_score={raw_score:.4f} is >3 std "
                    f"below median={median_so_far:.4f} -- applying penalty"
                )
                del model
                clear_memory()
                return raw_score - 1.0

        relative_excess = max(0.0, (target_avg_rank - reference_avg_rank) / max(reference_avg_rank, 1))
        penalized_score = raw_score - param_penalty_weight * relative_excess
        del model
        clear_memory()
        return penalized_score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial
    print(f"\n[Low-param BO] best trial: {best.params}, score={best.value:.4f}")

    final_hyperparameters = {
        "lora_alpha": best.params["lora_alpha"],
        "lora_dropout": best.params["lora_dropout"],
        "learning_rate": best.params["learning_rate"],
        "head_lr_multiplier": 15.0,
        "weight_decay": 0.01,
    }
    final_args = argparse.Namespace(
        model_name=args.model_name,
        task_name=args.task_name,
        seed=args.seed,
        local_files_only=args.local_files_only,
        full_train_epochs=args.full_train_epochs,
        mask_update_interval=20,
    )
    model, result = dynamic_pruning_train(
        final_args, tokenizer, train_full, official_dev, device,
        targets, best.params["initial_rank"], best.params["target_avg_rank"],
        final_hyperparameters,
        scoring_method=scoring_method,
    )
    return best.params, result


def dynamic_pruning_bo_search(
    args: argparse.Namespace,
    tokenizer: Any,
    train_inner: Dataset,
    dev_inner: Dataset,
    train_full: Dataset,
    official_dev: Dataset,
    device: torch.device,
    targets: Sequence[str],
    n_trials: int = 10,
) -> Tuple[Dict[str, Any], Any]:
    """v4.18: BO search over dynamic-pruning hyperparameters (initial_rank,
    target_avg_rank, learning_rate, lora_alpha, lora_dropout), using
    dynamic_pruning_train on a smaller inner-train/inner-dev split for
    each trial (cheap: ~1-2 min per trial per earlier timing), then a
    final full-scale run with the best found config.
    """
    _, metric_key = task_metric(args.task_name)

    reference_avg_rank = 2
    param_penalty_weight = 0.1

    def objective(trial: optuna.Trial) -> float:
        target_avg_rank = trial.suggest_int("target_avg_rank", 1, 5)
        initial_rank = trial.suggest_int(
            "initial_rank", target_avg_rank + 1, target_avg_rank + 4
        )
        learning_rate = trial.suggest_float(
            "learning_rate", 1e-5, 5e-4, log=True
        )
        lora_alpha = trial.suggest_int("lora_alpha", 16, 32)
        lora_dropout = trial.suggest_float("lora_dropout", 0.05, 0.20)

        # Use the SAME epoch count and budget-schedule proportions as the
        # final full-scale run (not a shortened epoch count), so the
        # cubic budget-decay schedule unfolds over the same *relative*
        # fraction of training. Instead, shrink the wall-clock cost by
        # using a smaller *sample* of train_inner (fewer steps per epoch,
        # same number of epochs => same schedule shape, just compressed
        # in absolute step count but not in relative timing).
        trial_args = argparse.Namespace(
            model_name=args.model_name,
            task_name=args.task_name,
            seed=args.seed,
            local_files_only=args.local_files_only,
            full_train_epochs=int(args.full_train_epochs),
            mask_update_interval=20,
        )
        hyperparameters = {
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "learning_rate": learning_rate,
            "head_lr_multiplier": 15.0,
            "weight_decay": 0.01,
        }
        shrunk_train_inner = train_inner.shuffle(seed=args.seed).select(
            range(min(len(train_inner), max(64, len(train_inner) // 4)))
        )
        model, result = dynamic_pruning_train(
            trial_args, tokenizer, shrunk_train_inner, dev_inner, device,
            targets, initial_rank, target_avg_rank, hyperparameters,
        )
        raw_score = float(result["metrics"].get(metric_key.replace("eval_", ""), -1.0))

        # Failure detection: if this trial's raw score is far below the
        # median of all previously-completed trials in this same search
        # (a sign of training divergence -- e.g. an unstable, too-high
        # learning rate combined with a shifting budget schedule), apply
        # a severe additional penalty so Optuna learns to avoid this
        # region of hyperparameter space, rather than risk it being
        # mistakenly selected as "best" due to inner-train/dev noise.
        completed_scores = [
            t.value for t in trial.study.trials
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        ]
        if len(completed_scores) >= 3:
            median_so_far = float(np.median(completed_scores))
            spread = float(np.std(completed_scores)) + 1e-6
            if raw_score < median_so_far - 3 * spread:
                print(
                    f"  [Failure detected] raw_score={raw_score:.4f} is >3 std "
                    f"below median={median_so_far:.4f} of completed trials "
                    f"-- likely training divergence, applying severe penalty"
                )
                del model
                clear_memory()
                return raw_score - 1.0

        relative_excess = (target_avg_rank - reference_avg_rank) / max(reference_avg_rank, 1)
        penalized_score = raw_score - param_penalty_weight * relative_excess
        del model
        clear_memory()
        return penalized_score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial
    print(f"\n[Dynamic-pruning BO] best trial: {best.params}, score={best.value:.4f}")

    final_hyperparameters = {
        "lora_alpha": best.params["lora_alpha"],
        "lora_dropout": best.params["lora_dropout"],
        "learning_rate": best.params["learning_rate"],
        "head_lr_multiplier": 15.0,
        "weight_decay": 0.01,
    }
    final_args = argparse.Namespace(
        model_name=args.model_name,
        task_name=args.task_name,
        seed=args.seed,
        local_files_only=args.local_files_only,
        full_train_epochs=args.full_train_epochs,
        mask_update_interval=20,
    )
    model, result = dynamic_pruning_train(
        final_args, tokenizer, train_full, official_dev, device,
        targets, best.params["initial_rank"], best.params["target_avg_rank"],
        final_hyperparameters,
    )
    return best.params, result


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
        "--n_module_types",
        type=int,
        default=6,
        help="Keep only the top-N module families by aggregate Fisher utility; 6 (max) keeps all, no-op.",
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
    )

    parser.add_argument(
        "--enable_group_smoothing",
        action="store_true",
    )

    parser.add_argument(
        "--smoothing_strength",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--search_smoothing_strength",
        action="store_true",
    )

    parser.add_argument(
        "--smoothing_strength_choices",
        default="0.0,0.25,0.5,0.75",
    )

    parser.add_argument(
        "--smoothing_groups",
        default="0-3,4-7,8-11",
    )

    parser.add_argument(
        "--smoothing_trigger_variance",
        type=float,
        default=-1.0,
    )

    parser.add_argument(
        "--disable_smoothing_budget_repair",
        action="store_true",
    )

    parser.add_argument(
        "--enable_dynamic_range",
        action="store_true",
    )

    parser.add_argument(
        "--dynamic_range_sensitivity",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--multi_objective",
        action="store_true",
    )

    parser.add_argument(
        "--enable_pruning",
        action="store_true",
    )

    parser.add_argument(
        "--pruner_type",
        default="median",
        choices=["median", "hyperband"],
    )

    parser.add_argument(
        "--pruner_warmup_steps",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--enable_warm_start",
        action="store_true",
    )

    parser.add_argument(
        "--warm_start_history_path",
        default="./bo_nas_results_v4_4_main/warm_start_history.json",
    )

    parser.add_argument(
        "--enable_fisher_prior_sampler",
        action="store_true",
    )

    parser.add_argument(
        "--fisher_prior_strength",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--enable_score_shrinkage",
        action="store_true",
    )

    parser.add_argument(
        "--shrinkage_tau",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--enable_adaptive_curvature",
        action="store_true",
    )

    parser.add_argument(
        "--curvature_kappa_cv",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--curvature_kappa_data",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--reference_data_size",
        type=float,
        default=20000,
    )

    parser.add_argument(
        "--gamma_min",
        type=float,
        default=0.3,
    )

    parser.add_argument(
        "--gamma_max",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--enable_redundancy_aware_allocation",
        action="store_true",
    )

    parser.add_argument(
        "--redundancy_strength",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--bo_time_budget_seconds",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--head_lr_multiplier",
        type=float,
        default=15.0,
    )

    parser.add_argument(
        "--search_head_lr_multiplier",
        action="store_true",
    )

    # -- v4.14: configurable BO learning-rate search range --
    parser.add_argument(
        "--lr_search_min",
        type=float,
        default=1.5e-5,
        help=(
            "Lower bound of the BO learning-rate search (log-uniform), "
            "previously hardcoded to 1.5e-5 for every task."
        ),
    )

    parser.add_argument(
        "--lr_search_max",
        type=float,
        default=6.0e-5,
        help=(
            "Upper bound of the BO learning-rate search (log-uniform), "
            "previously hardcoded to 6.0e-5 for every task. Widen this "
            "(e.g. to 1e-4 or 2e-4) to test whether the current range is "
            "too narrow compared to hand-tuned baselines."
        ),
    )

    # -- v4.15: configurable / optionally BO-searchable weight_decay --
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help=(
            "AdamW weight decay applied to both the LoRA adapter and "
            "classifier-head parameter groups. Was previously hardcoded to "
            "0.01 for every task. Note: since the Trainer here is built "
            "with a custom (optimizer, scheduler) pair, this value (not "
            "TrainingArguments.weight_decay) is the one that actually "
            "takes effect. Ignored per-trial when --search_weight_decay is "
            "set (BO searches it instead)."
        ),
    )

    parser.add_argument(
        "--search_weight_decay",
        action="store_true",
        help=(
            "Let BO search weight_decay in [0.0, 0.3] per trial instead of "
            "always using the fixed --weight_decay value. A fixed "
            "regularization strength may not be right for every task size "
            "-- small tasks (RTE, CoLA) may benefit from a different value "
            "than large ones (MNLI, QQP)."
        ),
    )

    # -- v4.16: dynamic mid-training reallocation (Phase 2 only) --
    parser.add_argument(
        "--enable_dynamic_reallocation",
        action="store_true",
        help=(
            "Re-probe the live Phase-2 model at one or more checkpoints "
            "during final training and reallocate rank across modules at "
            "the SAME total budget (transplanting learned LoRA weights into "
            "the reshaped modules), instead of keeping the rank_pattern "
            "fixed for the whole of Phase 2. This is the offline-vs-online "
            "distinction between this method and AdaLoRA/DoRA -- opt-in, "
            "and Phase 0/1 (Fisher probe, BO) are unaffected either way."
        ),
    )

    parser.add_argument(
        "--reallocation_checkpoints",
        default="0.3,0.6",
        help=(
            "Comma-separated fractions of total Phase-2 training steps at "
            "which to re-probe and reallocate, e.g. '0.3,0.6' reallocates "
            "at 30%% and 60%% of training. Only used when "
            "--enable_dynamic_reallocation is set."
        ),
    )

    parser.add_argument(
        "--reallocation_probe_samples",
        type=int,
        default=128,
        help=(
            "Number of training examples used for the Fisher re-probe at "
            "each reallocation checkpoint. Kept small by default since this "
            "runs mid-training and should be cheap relative to a training "
            "step budget; only used when --enable_dynamic_reallocation is "
            "set."
        ),
    )

    parser.add_argument(
        "--enable_dora_style_scoring",
        action="store_true",
        help=(
            "Use DoRA's own importance metric (actual weight-update "
            "contribution ratio, computed from the warmed-up model's "
            "B@A after warmup) for the initial Phase-0 allocation, "
            "instead of the gradient-based Fisher probe. Requires "
            "--warmup_steps > 0 (B must be non-zero). This isolates "
            "whether the scoring signal itself -- not search budget or "
            "probe timing -- is the bottleneck versus DoRA."
        ),
    )
    parser.add_argument(
        "--enable_ema_fisher_tracking",
        action="store_true",
        help=(
            "v4.17: instead of re-probing with a fresh, independent Fisher "
            "pass at each --enable_dynamic_reallocation checkpoint, "
            "continuously accumulate an exponential-moving-average "
            "importance score for every module using the real gradients "
            "from every Phase-2 training step (near-zero extra cost, via "
            "forward+backward hooks). At each checkpoint, the accumulated "
            "EMA score is used directly instead of a separate probe pass. "
            "Only takes effect together with --enable_dynamic_reallocation; "
            "with it off, this flag has no effect."
        ),
    )
    parser.add_argument(
        "--ema_fisher_beta",
        type=float,
        default=0.9,
        help=(
            "EMA decay for --enable_ema_fisher_tracking: "
            "new_score = beta*old_score + (1-beta)*current_step_score. "
            "Matches DoRA's own sensitivity_beta default (0.9)."
        ),
    )
    parser.add_argument(
        "--reallocation_use_stale_redundancy",
        action="store_true",
        help=(
            "By default, each reallocation checkpoint recomputes the "
            "module-redundancy matrix from its own fresh probe (the live, "
            "partially-trained model may have different inter-module "
            "correlations than the untrained Phase-0 model). Set this flag "
            "to instead reuse the original Phase-0 redundancy matrix at "
            "every checkpoint. Only affects runs with both "
            "--enable_dynamic_reallocation and "
            "--enable_redundancy_aware_allocation set."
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

    v47_label = (
        v46_label + "_v4.7[" + "+".join(own_mechanisms) + "]"
        if own_mechanisms
        else v46_label
    )

    if (
        float(getattr(args, "lr_search_min", 1.5e-5)) != 1.5e-5
        or float(getattr(args, "lr_search_max", 6.0e-5)) != 6.0e-5
    ):
        return v47_label + "_v4.14[widelr]"

    return v47_label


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

    if args.lr_search_min <= 0 or args.lr_search_max <= args.lr_search_min:
        raise ValueError(
            "Require 0 < --lr_search_min < --lr_search_max"
        )

    if args.multi_objective and args.enable_pruning:
        print(
            "[Warning] --multi_objective and --enable_pruning were both "
            "set; pruning will be disabled for this run (Optuna pruners "
            "require a single scalar objective)."
        )

    args.label_smoothing = (
        0.0
        if (args.task_name in NO_SMOOTHING or num_labels(args.task_name) == 1)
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
        f"[v4.14] lr_search_range=[{args.lr_search_min:.2e},"
        f"{args.lr_search_max:.2e}]"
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

    stats, shrinkage_info = shrink_fisher_scores(
        stats,
        enable=args.enable_score_shrinkage,
        tau=args.shrinkage_tau,
    )
    stats, costs, module_type_filter_info = filter_module_types(
        stats,
        costs,
        args.n_module_types,
    )

    dynamic_min, dynamic_max, dynamic_range_info = adjust_avg_rank_range(
        args, stats
    )
    args.min_avg_rank, args.max_avg_rank = dynamic_min, dynamic_max

    fisher_cv = float(dynamic_range_info["fisher_spread"]["cv"])

    utility_gamma, curvature_info = compute_utility_gamma(
        fisher_cv,
        len(train_inner),
        args,
    )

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
        reallocation_log,
    ) = final_train(
        args,
        tokenizer,
        train_full,
        official_dev,
        device,
        targets,
        allocation,
        selected["best_hyperparams"],
        stats=stats,
        costs=costs,
        redundancy=redundancy,
        utility_gamma=utility_gamma,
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
        "dynamic_reallocation_enabled": bool(
            getattr(args, "enable_dynamic_reallocation", False)
        ),
        "dynamic_reallocation_log": reallocation_log,
        "dynamic_reallocation_num_events": len(reallocation_log),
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