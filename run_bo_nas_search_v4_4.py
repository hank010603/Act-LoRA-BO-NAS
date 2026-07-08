#!/usr/bin/env python3
"""
Act-LoRA-BO-NAS v4.4
Fisher-Guided Budget-and-Allocation BO-NAS

Main method:
  * BO chooses average rank (therefore total LoRA parameter budget) and training hparams.
  * A task-aware Fisher probe measured once on an inner-train split ranks 36 q/k/v modules.
  * For every BO budget, an exact discrete allocator distributes rank module-wise.
  * BO uses inner-dev only; official GLUE validation is used once after final retraining.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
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
    TrainingArguments,
    default_data_collator,
    get_cosine_schedule_with_warmup,
    set_seed,
)

try:
    import optuna
    from optuna.samplers import TPESampler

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
            )
            for name in names
        }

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
        }

        del model
        clear_memory()

        return stats, costs, diagnostic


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

    choices = []

    for name in names:
        rank_cost = int(costs[name]) // unit
        score = max(float(stats[name].score), 1e-8)

        choices.append(
            [
                (
                    rank,
                    rank * rank_cost,
                    score * math.log1p(rank),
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
    ):
        self.args = args
        self.tokenizer = tokenizer
        self.train = train
        self.dev = dev
        self.device = device

        self.targets = list(targets)
        self.stats = dict(stats)
        self.costs = dict(costs)

        self.metric_name, self.metric_key = task_metric(
            args.task_name
        )

        self.compute_metrics = metric_fn(args.task_name)

        self.reference_budget = budget_from_avg(
            self.costs,
            args.reference_avg_rank,
        )

        self.history: List[Dict[str, Any]] = []

    def suggest(
        self,
        trial: optuna.Trial,
    ) -> Dict[str, Any]:
        return {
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

    def objective(
        self,
        trial: optuna.Trial,
    ) -> float:
        config = self.suggest(trial)

        model = None
        trainer = None

        try:
            seed_all(self.args.seed)

            allocation = allocate_exact(
                self.stats,
                self.costs,
                budget_from_avg(
                    self.costs,
                    config["avg_rank"],
                ),
                self.args.min_module_rank,
                self.args.max_module_rank,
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
                f"drop={config['lora_dropout']:.3f}"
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
                eval_steps=max(
                    100,
                    self.args.bo_steps // 4,
                ),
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
                "rank_pattern": allocation.rank_pattern,
                "rank_summary": verification[
                    "rank_summary"
                ],
                "metrics": metrics,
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

            return fitness

        except Exception as exc:
            import traceback

            traceback.print_exc()

            self.history.append(
                {
                    "trial": trial.number + 1,
                    "config": config,
                    "fitness": -1.0,
                    "error": str(exc),
                }
            )

            return -1.0

        finally:
            del trainer
            del model
            clear_memory()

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
            f"{self.args.param_penalty_weight}"
        )

        sampler = TPESampler(
            seed=self.args.seed,
            n_startup_trials=self.args.n_startup,
            multivariate=True,
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
        )

        study.enqueue_trial(
            {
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
        )

        study.optimize(
            self.objective,
            n_trials=self.args.n_trials,
            show_progress_bar=False,
        )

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

        allocation = allocate_exact(
            self.stats,
            self.costs,
            budget_from_avg(
                self.costs,
                int(best.params["avg_rank"]),
            ),
            self.args.min_module_rank,
            self.args.max_module_rank,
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
            "best_hyperparams": hyperparameters,
        }

        print(
            f"\n🏆 selected: "
            f"avg_rank={selected['avg_rank']}, "
            f"inner={selected['inner_score']:.6f}, "
            f"fitness={selected['fitness']:.6f}, "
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

    return parser.parse_args()


def main() -> None:
    args = parse_args()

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
    print("🚩 Act-LoRA-BO-NAS v4.4 MAIN METHOD")
    print(
        "[Mode] BO selects total LoRA capacity; "
        "Fisher selects module-wise rank allocation"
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

    tokenizer, train_full, official_dev = prepare_data(
        args
    )

    train_inner, dev_inner = inner_split(
        train_full,
        args,
    )

    stats, costs, diagnostic = FisherMeasurer(
        args,
        train_inner,
        device,
        targets,
    ).measure()

    reference_budget = budget_from_avg(
        costs,
        args.reference_avg_rank,
    )

    dump(
        Path(args.output_dir)
        / "fisher_measurement.json",
        {
            "method": (
                "v4.4_fisher_guided_budget_and_allocation_bo_nas"
            ),
            "args": vars(args),
            "fisher_diagnostic": diagnostic,
            "reference_avg_rank": args.reference_avg_rank,
            "reference_lora_only_budget": reference_budget,
            "module_stats": {
                name: asdict(stat)
                for name, stat in stats.items()
            },
        },
    )

    selected, allocation, history = MainBOSearch(
        args,
        tokenizer,
        train_inner,
        dev_inner,
        device,
        targets,
        stats,
        costs,
    ).run()

    dump(
        Path(args.output_dir)
        / "bo_search_results.json",
        {
            "method": (
                "v4.4_bo_budget_plus_hyperparameters_"
                "fisher_module_allocation"
            ),
            "selection_objective": (
                "inner_dev_metric - param_penalty_weight * "
                "max(0, (lora_only_params - reference_lora_only_budget) / "
                "reference_lora_only_budget)"
            ),
            "reference_avg_rank": args.reference_avg_rank,
            "reference_lora_only_budget": reference_budget,
            "selected_candidate": selected,
            "selected_allocation": asdict(allocation),
            "history": history,
            "args": vars(args),
        },
    )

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
        "method": (
            "v4.4_fisher_guided_budget_and_allocation_bo_nas"
        ),
        "selection_objective": (
            "inner_dev_metric - param_penalty_weight * "
            "max(0, (lora_only_params - reference_lora_only_budget) / "
            "reference_lora_only_budget)"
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
        "[v4.4 Fisher-Guided Budget-and-Allocation BO-NAS]"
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
    print(
        f"Best hparams="
        f"{selected['best_hyperparams']}"
    )
    print(
        f"Saved: "
        f"{Path(args.output_dir) / 'final_results.json'}"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()