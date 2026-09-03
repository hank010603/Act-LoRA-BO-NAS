#!/usr/bin/env python3
"""
Standalone DoRA (Mao et al., 2024, "Dynamic Rank Distribution") baseline
runner, ported from the official repo:
    https://github.com/MIkumikumi0116/DoRA

v2 of this script: instead of doing our own LR grid search, this version
uses the DoRA paper's own reported official hyperparameters directly
(Table 8 in the paper's appendix), which give a specific learning rate,
batch size, epoch count, regularization_loss_alpha, and pruning step
interval for every one of the 8 GLUE tasks:

  Task    lr      batch  epochs  reg_alpha  prune_interval
  RTE     2e-3    16     80      0.5        10
  MRPC    2.5e-3  16     30      0.3        10
  STS-B   3e-3    16     45      0.3        10
  CoLA    2e-3    16     45      0.3        10
  SST-2   8e-4    64     60      0.5        10
  QNLI    3.5e-3  16     12      0.5        50
  QQP     1e-3    16     10      0.3        50
  MNLI    3e-3    32     10      0.3        50

This directly addresses two problems found in the earlier (search-based)
version of this script:
  1. It was using this project's own epoch schedule (e.g. RTE=20 epochs)
     instead of the paper's own schedule (RTE=80 epochs) -- a method that
     relies on gradually pruning during training needs the training
     budget it was actually designed for; cutting it to a quarter of the
     intended length likely explains much of the underperformance seen
     with the search-based version.
  2. It was searching a self-chosen LR grid instead of using the paper's
     own reported value, which is both unnecessary (the paper already
     reports it) and a worse basis for comparison (a narrow self-chosen
     grid may simply miss the paper's actual optimum, as happened here:
     the paper's lr=2e-3 for RTE was never in our earlier search grid,
     which only went up to 1e-3).

The rank/module scope is still kept aligned with this project's other
same-environment baselines (query/value only, target rank chosen so the
final param budget matches 331,776), rather than the paper's literal
target_modules (6 linear types) and rank=8 -- using their full scope
would make the final param budget incomparable to the rest of this
project's results at the same nominal rank.
"""
import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

import numpy as np
import torch
import torch.nn as nn
import evaluate as hf_evaluate
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    default_data_collator,
    get_linear_schedule_with_warmup,
    set_seed,
)

TASK_KEYS = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
}

NO_SMOOTHING = {"cola", "rte", "mrpc"}

# DoRA paper's own official Table 8 (appendix E, "Hyper Parameter").
# batch_size here is the paper's reported value; lr/epochs/regularization
# coefficient/prune interval are used exactly as reported.
DORA_OFFICIAL_HPARAMS = {
    "rte":   {"lr": 2e-3,   "batch_size": 16, "epochs": 80, "reg_alpha": 0.5, "prune_interval": 10},
    "mrpc":  {"lr": 2.5e-3, "batch_size": 16, "epochs": 30, "reg_alpha": 0.3, "prune_interval": 10},
    "stsb":  {"lr": 3e-3,   "batch_size": 16, "epochs": 45, "reg_alpha": 0.3, "prune_interval": 10},
    "cola":  {"lr": 2e-3,   "batch_size": 16, "epochs": 45, "reg_alpha": 0.3, "prune_interval": 10},
    "sst2":  {"lr": 8e-4,   "batch_size": 64, "epochs": 60, "reg_alpha": 0.5, "prune_interval": 10},
    "qnli":  {"lr": 3.5e-3, "batch_size": 16, "epochs": 12, "reg_alpha": 0.5, "prune_interval": 50},
    "qqp":   {"lr": 1e-3,   "batch_size": 16, "epochs": 10, "reg_alpha": 0.3, "prune_interval": 50},
    "mnli":  {"lr": 3e-3,   "batch_size": 32, "epochs": 10, "reg_alpha": 0.3, "prune_interval": 50},
}


def num_labels(task):
    if task == "stsb":
        return 1
    return 3 if task == "mnli" else 2


def task_metric(task):
    if task == "stsb":
        return "pearson", "eval_pearson"
    if task == "cola":
        return "matthews_correlation", "eval_matthews_correlation"
    if task in {"mrpc", "qqp"}:
        return "f1", "eval_f1"
    return "accuracy", "eval_accuracy"


# ---------------------------------------------------------------------------
# Ported from Finetune_Utils.py: Adaptive_Lora_Linear / pruning logic
# ---------------------------------------------------------------------------
class AdaptiveLoraLinear(nn.Module):
    def __init__(self, linear: nn.Linear, start_rank: int, lora_alpha: int, lora_dropout: float):
        super().__init__()
        self.linear = linear
        self.linear.weight.requires_grad = False
        if linear.bias is not None:
            self.linear.bias.requires_grad = False

        self.lora_dropout = nn.Dropout(lora_dropout)
        self.lora_a_linear = nn.Linear(linear.in_features, start_rank, bias=False)
        self.lora_scaler = nn.Parameter(torch.zeros(start_rank, dtype=torch.float32))
        self.lora_b_linear = nn.Linear(start_rank, linear.out_features, bias=False)
        self.lora_scaling = lora_alpha / start_rank

        nn.init.kaiming_uniform_(self.lora_a_linear.weight)
        nn.init.kaiming_uniform_(self.lora_b_linear.weight)

    def forward(self, feature):
        hidden = self.linear(feature)
        lora_hidden = self.lora_dropout(feature)
        lora_hidden = self.lora_a_linear(lora_hidden)
        lora_hidden = lora_hidden * self.lora_scaler
        lora_hidden = self.lora_b_linear(lora_hidden)
        lora_hidden = lora_hidden * self.lora_scaling
        return hidden + lora_hidden


def apply_adaptive_lora(model, target_modules, start_rank, lora_alpha, lora_dropout):
    for module_name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and any(t in module_name for t in target_modules):
            name_parts = module_name.split(".")
            sub_module = model
            for part in name_parts[:-1]:
                sub_module = getattr(sub_module, part)
            lora_linear = AdaptiveLoraLinear(module, start_rank, lora_alpha, lora_dropout)
            setattr(sub_module, name_parts[-1], lora_linear)

    for param_name, param in model.named_parameters():
        if "lora" in param_name:
            param.requires_grad = True
        elif "classifier" in param_name.lower() or ".score" in param_name.lower():
            param.requires_grad = True
        else:
            param.requires_grad = False


class DoraPruner:
    def __init__(self, model, max_step, start_rank, end_avg_rank,
                 start_prune_step_ratio, end_prune_step_ratio,
                 prune_interval_step, sensitivity_beta, eps):
        self.model = model
        self.max_step = max_step
        self.start_rank = start_rank
        self.end_avg_rank = end_avg_rank
        self.start_prune_step_ratio = start_prune_step_ratio
        self.end_prune_step_ratio = end_prune_step_ratio
        self.prune_interval_step = prune_interval_step
        self.sensitivity_beta = sensitivity_beta
        self.eps = eps
        self.sensitivity_score_dict = {}
        self.finally_mask_dict = {}

    def _adaptive_modules(self):
        return [(name, m) for name, m in self.model.named_modules() if isinstance(m, AdaptiveLoraLinear)]

    def regularization_loss(self, current_step):
        current_prune_step, max_prune_step = self.get_prune_step(current_step)
        device = next(self.model.parameters()).device
        if current_prune_step > max_prune_step:
            return torch.tensor(0.0, dtype=torch.float32, device=device)

        n = 0
        sum_var = torch.tensor(0.0, dtype=torch.float32, device=device)
        for _, module in self._adaptive_modules():
            n += 1
            a_var = module.lora_a_linear.weight.var(dim=1)
            b_var = module.lora_b_linear.weight.var(dim=0)
            sum_var = sum_var + a_var.sum() + b_var.sum()

        if n == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=device)
        return sum_var / (n * 2 * self.start_rank)

    def get_prune_step(self, current_step):
        current_prune_step = int(current_step - self.max_step * self.start_prune_step_ratio)
        max_prune_step = int(self.max_step * (1 - self.start_prune_step_ratio - self.end_prune_step_ratio))
        return current_prune_step, max_prune_step

    def update_importance_score(self):
        with torch.no_grad():
            for name, module in self._adaptive_modules():
                delta_w = module.lora_b_linear.weight @ (
                    module.lora_a_linear.weight * module.lora_scaler.unsqueeze(1)
                )
                norm_w = delta_w.norm(p="fro") + self.eps

                product_i = torch.einsum(
                    "ik,kj->kij",
                    module.lora_b_linear.weight,
                    module.lora_a_linear.weight * module.lora_scaler.unsqueeze(1),
                )
                norm_i = product_i.norm(p="fro", dim=(1, 2))
                score_i = norm_i / norm_w

                if name not in self.sensitivity_score_dict:
                    self.sensitivity_score_dict[name] = torch.zeros_like(score_i)
                    self.finally_mask_dict[name] = torch.zeros_like(score_i)

                self.sensitivity_score_dict[name] = (
                    self.sensitivity_beta * self.sensitivity_score_dict[name]
                    + (1 - self.sensitivity_beta) * score_i
                )

    def prune_lora_scaler(self, current_step):
        current_prune_step, max_prune_step = self.get_prune_step(current_step)

        if current_prune_step > max_prune_step:
            with torch.no_grad():
                for name, module in self._adaptive_modules():
                    module.lora_scaler[self.finally_mask_dict[name]] = 0
            return False

        self.update_importance_score()
        if current_prune_step < 0:
            return False
        if not (current_prune_step % self.prune_interval_step == 0 or current_prune_step == max_prune_step):
            return False

        with torch.no_grad():
            score_dict = {name: self.sensitivity_score_dict[name] for name, _ in self._adaptive_modules()}
            all_score = torch.cat(list(score_dict.values()))

            prune_rank_rate = ((self.start_rank - self.end_avg_rank) / self.start_rank) * (
                (current_prune_step / max_prune_step) ** 3
            )
            prune_rank_num = int(all_score.numel() * prune_rank_rate)
            threshold = torch.kthvalue(all_score, max(prune_rank_num, 1)).values

            for name, module in self._adaptive_modules():
                module.lora_scaler[score_dict[name] <= threshold] = 0
                if current_prune_step == max_prune_step:
                    self.finally_mask_dict[name] = score_dict[name] <= threshold

        return current_prune_step == max_prune_step

    def pruned_param_num(self):
        total = 0
        for _, module in self._adaptive_modules():
            surviving = (module.lora_scaler != 0.0).sum().item()
            total += surviving * module.lora_a_linear.weight.shape[1]
            total += surviving * module.lora_b_linear.weight.shape[0]
        return total

    def trainable_param_num(self):
        total = 0
        for _, module in self._adaptive_modules():
            total += (
                module.lora_a_linear.weight.numel()
                + module.lora_scaler.numel()
                + module.lora_b_linear.weight.numel()
            )
        return total


def prepare_data(task, tokenizer):
    raw = load_dataset("glue", task)
    first_key, second_key = TASK_KEYS[task]

    def preprocess(examples):
        if second_key is None:
            return tokenizer(examples[first_key], truncation=True, padding="max_length", max_length=128)
        return tokenizer(examples[first_key], examples[second_key], truncation=True, padding="max_length", max_length=128)

    raw = raw.map(preprocess, batched=True)
    val_key = "validation_matched" if task == "mnli" else "validation"
    return raw["train"], raw[val_key]


def make_compute_metrics(task):
    metric = hf_evaluate.load("glue", task)
    regression = task == "stsb"

    def compute(predictions, label_ids):
        values = np.squeeze(predictions) if regression else np.argmax(predictions, axis=1)
        return metric.compute(predictions=values, references=label_ids)

    return compute


def evaluate_model(model, eval_dataset, device, compute_metrics):
    model.eval()
    loader = DataLoader(eval_dataset, batch_size=64, shuffle=False, collate_fn=default_data_collator, num_workers=0)
    allowed_keys = {"input_ids", "attention_mask", "token_type_ids"}
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            inputs, labels = {}, None
            for k, v in batch.items():
                if k in ("label", "labels"):
                    labels = v
                elif k in allowed_keys and isinstance(v, torch.Tensor):
                    inputs[k] = v.to(device)
            outputs = model(**inputs)
            all_logits.append(outputs.logits.detach().cpu().numpy())
            all_labels.append(labels.numpy())
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    model.train()
    return compute_metrics(logits, labels)


def train_and_eval(
    model, pruner, train_dataset, eval_dataset, device,
    learning_rate, max_steps, batch_size, warmup_ratio, weight_decay,
    grad_clip, regularization_loss_alpha, seed, compute_metrics, log_every=None,
):
    """Manual training loop, ordered exactly as the official repo's train():
    forward -> reg_loss -> backward -> clip -> optimizer.step() ->
    zero_grad() -> lr_scheduler.step() -> prune_lora_scaler(step).
    Classifier head uses a 15x-higher LR than the adapter (this project's
    convention; found necessary here too -- without it, loss stayed flat
    near ln(2) regardless of adapter LR across an entire 5-value grid).
    """
    torch.manual_seed(seed)
    model.train()

    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=default_data_collator, num_workers=0)

    adapter_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "classifier" in name.lower() or ".score" in name.lower():
            head_params.append(param)
        else:
            adapter_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": learning_rate},
            {"params": head_params, "lr": learning_rate * 15.0},
        ],
        weight_decay=weight_decay,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(max_steps * warmup_ratio)), num_training_steps=max_steps
    )

    allowed_keys = {"input_ids", "attention_mask", "token_type_ids"}
    data_iter = iter(loader)
    losses, reg_losses = [], []

    for step in range(1, max_steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        inputs, labels = {}, None
        for k, v in batch.items():
            if k in ("label", "labels"):
                labels = v.to(device)
            elif k in allowed_keys and isinstance(v, torch.Tensor):
                inputs[k] = v.to(device)
        inputs["labels"] = labels

        outputs = model(**inputs)
        true_label_loss = outputs.loss

        reg_loss = pruner.regularization_loss(step)
        loss = true_label_loss + regularization_loss_alpha * reg_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter_params + head_params, grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        prune_finished = pruner.prune_lora_scaler(step)

        losses.append(float(true_label_loss.detach().cpu()))
        reg_losses.append(float(reg_loss.detach().cpu()))

        if log_every and (step == 1 or step % log_every == 0):
            print(f"  step {step}/{max_steps}: loss={np.mean(losses[-log_every:]):.4f}, "
                  f"reg_loss={np.mean(reg_losses[-log_every:]):.5f}")
        if prune_finished:
            print(f"  [step {step}] pruning finished, effective params={pruner.pruned_param_num():,}")

    print(f"  training done: mean_loss={np.mean(losses):.4f}")
    metrics = evaluate_model(model, eval_dataset, device, compute_metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_name", required=True, choices=list(TASK_KEYS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--end_avg_rank", type=int, default=9,
                         help="final target rank; 9 on query/value matches your 331,776-param fixed budget. "
                              "Ignored in meaning (not in mechanism) when --full_module_scope is set: rank is "
                              "still per-module, but with 6x more modules the total param budget is ~3x larger.")
    parser.add_argument(
        "--full_module_scope",
        action="store_true",
        help=(
            "Apply LoRA to all 6 linear types the DoRA paper's official config actually covers "
            "(query, key, value, attention.output, intermediate, output) instead of the 2-module "
            "(query, value) subset used elsewhere in this project to align parameter budgets. "
            "The paper's Table 8 hyperparameters (learning rate in particular) were tuned for this "
            "full 6-module scope; using them with only 2 modules concentrates the same update "
            "magnitude onto 1/3 of the parameter space, which is the most likely explanation for "
            "the training divergence observed on QNLI/STS-B (loss exceeding 16) with the 2-module "
            "scope. This flag trades away exact param-budget alignment with the other same-"
            "environment baselines in exchange for matching the paper's actual tuning regime."
        ),
    )
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    hparams = DORA_OFFICIAL_HPARAMS[args.task_name]

    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    train_full, official_dev = prepare_data(args.task_name, tokenizer)

    metric_name, metric_key = task_metric(args.task_name)
    compute_metrics = make_compute_metrics(args.task_name)

    epochs = hparams["epochs"]
    batch_size = hparams["batch_size"]
    lr = hparams["lr"]
    regularization_loss_alpha = hparams["reg_alpha"]
    prune_interval = hparams["prune_interval"]

    total_steps = math.ceil(len(train_full) / batch_size) * epochs  # GRAD_ACCUM=1, matching official repo
    start_rank = math.ceil(args.end_avg_rank * 1.5)

    lora_alpha = 8
    lora_dropout = 0.1
    sensitivity_beta = 0.9
    eps = 1e-8
    start_prune_step_ratio = 0.15
    end_prune_step_ratio = 0.5
    weight_decay = 0.01
    warmup_ratio = 0.06
    grad_clip = 1.0
    if args.full_module_scope:
        # The paper's own scope: 6 linear types, matching what Table 8's
        # hyperparameters were actually tuned for.
        target_modules = ["query", "key", "value", "attention.output", "intermediate", "output"]
    else:
        target_modules = ["query", "value"]

    print(f"[DoRA baseline, official hparams] task={args.task_name}")
    print(f"  lr={lr:.2e}, batch_size={batch_size}, epochs={epochs}, "
          f"reg_alpha={regularization_loss_alpha}, prune_interval={prune_interval}")
    print(f"  start_rank={start_rank}, end_avg_rank={args.end_avg_rank}, total_steps={total_steps}")

    base = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=num_labels(args.task_name))
    apply_adaptive_lora(base, target_modules, start_rank, lora_alpha, lora_dropout)
    model = base.to(device)
    pruner = DoraPruner(
        model, max_step=total_steps, start_rank=start_rank, end_avg_rank=args.end_avg_rank,
        start_prune_step_ratio=start_prune_step_ratio, end_prune_step_ratio=end_prune_step_ratio,
        prune_interval_step=prune_interval, sensitivity_beta=sensitivity_beta, eps=eps,
    )

    trainable = pruner.trainable_param_num()
    print(f"trainable (pre-pruning, at start_rank)={trainable:,}")

    final_metrics = train_and_eval(
        model, pruner, train_full, official_dev, device,
        learning_rate=lr, max_steps=total_steps, batch_size=batch_size,
        warmup_ratio=warmup_ratio, weight_decay=weight_decay, grad_clip=grad_clip,
        regularization_loss_alpha=regularization_loss_alpha, seed=args.seed,
        compute_metrics=compute_metrics, log_every=max(200, total_steps // 10),
    )

    final_score = float(final_metrics.get(metric_name, 0.0))
    lora_only_params = pruner.pruned_param_num()

    payload = {
        "task_name": args.task_name,
        "method": "DoRA (Mao et al. 2024, official Table-8 hyperparameters, same-environment baseline, v2)",
        "seed": args.seed,
        "hparams_used": hparams,
        "start_rank": start_rank,
        "end_avg_rank": args.end_avg_rank,
        "final_metric_key": metric_key,
        "final_score": final_score,
        "final_eval_results": final_metrics,
        "lora_only_params": int(lora_only_params),
        "trainable_params_pre_pruning": int(trainable),
    }
    out_path = Path(args.output_dir) / "final_results.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    print(f"\n=== FINAL: {args.task_name} seed={args.seed} ===")
    print(f"final_score={final_score:.4f} ({metric_name})")
    print(f"lora_only_params={lora_only_params:,}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()