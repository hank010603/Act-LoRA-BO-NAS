#!/usr/bin/env python3
"""
Standalone AdaLoRA baseline runner.

Goal: get a same-environment AdaLoRA result per GLUE task, at the SAME
final parameter budget you've been using for your fixed-budget experiments
(331,776 params = avg_rank 9 over 24 query/value modules on RoBERTa-base),
so it can be placed in the same comparison table as your "uniform LoRA"
and "Fisher-guided" results.

This is deliberately standalone -- it does NOT touch run_bo_nas_v4.16.py.
It does a lightweight learning-rate search (a handful of candidates,
picked by inner-dev, same spirit as your BO pipeline but far cheaper),
then a full training run evaluated once on the official validation set.

Usage:
    python run_adalora_baseline.py --task_name rte --seed 42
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
import evaluate as hf_evaluate
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    default_data_collator,
    set_seed,
)
from peft import AdaLoraConfig, TaskType, get_peft_model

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

# Same fixed epoch schedule you've used throughout, for apples-to-apples
# comparison against your uniform-LoRA and Fisher-guided results.
TASK_EPOCHS = {
    "cola": 20, "rte": 20, "mrpc": 15, "stsb": 10,
    "qnli": 8, "sst2": 5, "mnli": 5, "qqp": 5,
}

NO_SMOOTHING = {"cola", "rte", "mrpc"}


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


def build_model(task, target_r, init_r, tinit, tfinal, deltaT, lora_alpha, lora_dropout, total_step):
    base = AutoModelForSequenceClassification.from_pretrained(
        "roberta-base", num_labels=num_labels(task)
    )
    config = AdaLoraConfig(
        task_type=TaskType.SEQ_CLS,
        init_r=init_r,
        target_r=target_r,
        tinit=tinit,
        tfinal=tfinal,
        deltaT=deltaT,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["query", "value"],
        modules_to_save=["classifier"],
        # Bug fix: this was never set (defaulted to None), which likely
        # broke AdaLoRA's cubic pruning schedule -- it needs to know the
        # total step count to know what fraction of training it's at when
        # deciding how aggressively to prune.
        total_step=total_step,
    )
    return get_peft_model(base, config)


def manual_train_and_eval(
    model, train_dataset, eval_dataset, tokenizer, compute_metrics,
    metric_key, learning_rate, max_steps, batch_size, grad_accum_steps,
    warmup_ratio, label_smoothing, device, seed, log_every=None,
):
    """Hand-rolled training loop, used instead of HF Trainer + callback.

    We found empirically (and then confirmed via the transformers version
    installed here, 4.40.2) that this version's TrainerCallback does not
    expose an on_optimizer_step hook, and using on_step_end silently never
    triggered AdaLoRA's update_and_allocate() either (rank_pattern stayed
    None across a full 20-epoch run). Rather than keep guessing at which
    callback hook name works in which transformers version, this manual
    loop calls model.base_model.update_and_allocate(step) directly, exactly
    where PEFT's own docs show it belongs: after optimizer.step(), before
    zero_grad(). This removes the dependency on Trainer callback internals
    entirely.
    """
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup

    torch.manual_seed(seed)
    model.train()

    loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=default_data_collator, num_workers=0,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate, weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(max_steps * warmup_ratio)),
        num_training_steps=max_steps,
    )

    allowed_keys = {"input_ids", "attention_mask", "token_type_ids", "labels", "label"}
    step = 0
    accum_count = 0
    data_iter = iter(loader)
    losses = []

    optimizer.zero_grad(set_to_none=True)

    while step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        inputs = {}
        for k, v in batch.items():
            if k in allowed_keys and isinstance(v, torch.Tensor):
                key = "labels" if k == "label" else k
                inputs[key] = v.to(device)

        outputs = model(**inputs)
        loss = outputs.loss / grad_accum_steps
        loss.backward()
        accum_count += 1

        if accum_count == grad_accum_steps:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            # This is the call PEFT's own docs require: right after
            # optimizer.step(), before zero_grad(). model.base_model here
            # is the AdaLoraModel wrapper (get_peft_model returns a
            # PeftModel whose .base_model is the AdaLoraModel).
            model.base_model.update_and_allocate(step)
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            step += 1

            losses.append(float(outputs.loss.detach().cpu()))
            if log_every and (step == 1 or step % log_every == 0):
                print(f"  step {step}/{max_steps}: loss={np.mean(losses[-log_every:]):.4f}")

    print(f"  training done: mean_loss={np.mean(losses):.4f}")

    # Evaluate
    model.eval()
    eval_loader = DataLoader(
        eval_dataset, batch_size=64, shuffle=False,
        collate_fn=default_data_collator, num_workers=0,
    )
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in eval_loader:
            inputs = {}
            labels = None
            for k, v in batch.items():
                if k in allowed_keys and isinstance(v, torch.Tensor):
                    if k in ("labels", "label"):
                        labels = v
                    else:
                        inputs[k] = v.to(device)
            outputs = model(**inputs)
            all_logits.append(outputs.logits.detach().cpu().numpy())
            all_labels.append(labels.numpy())

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    class _Pred:
        pass
    pred = _Pred()
    pred.predictions = logits
    pred.label_ids = labels
    metrics = compute_metrics(pred)
    metrics = {f"eval_{k}": v for k, v in metrics.items()}
    model.train()
    return metrics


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

    def compute(pred):
        logits = pred.predictions
        values = np.squeeze(logits) if regression else np.argmax(logits, axis=1)
        return metric.compute(predictions=values, references=pred.label_ids)

    return compute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_name", required=True, choices=list(TASK_KEYS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_r", type=int, default=9, help="final rank, matches 331,776-param budget")
    parser.add_argument("--init_r", type=int, default=14, help="~1.5x target_r, standard AdaLoRA convention")
    parser.add_argument("--lr_candidates", default="1e-4,3e-4,5e-4",
                         help="comma-separated LR candidates for the lightweight search")
    parser.add_argument("--search_steps", type=int, default=300,
                         help="short-training steps used to pick the best LR candidate")
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    train_full, official_dev = prepare_data(args.task_name, tokenizer)

    # inner split for the lightweight LR search (same spirit as your BO
    # pipeline's inner-dev, kept simple here)
    pool = train_full.shuffle(seed=args.seed).select(range(min(30000, len(train_full))))
    split = pool.train_test_split(test_size=0.10, seed=args.seed)
    inner_train, inner_dev = split["train"], split["test"]

    label_smoothing = 0.0 if (args.task_name in NO_SMOOTHING or num_labels(args.task_name) == 1) else 0.1
    metric_name, metric_key = task_metric(args.task_name)
    compute_metrics = make_compute_metrics(args.task_name)

    epochs = TASK_EPOCHS[args.task_name]
    total_steps = math.ceil(len(train_full) / (16 * 2)) * epochs
    tinit = max(1, int(total_steps * 0.10))
    tfinal = max(tinit + 1, int(total_steps * 0.50))
    deltaT = max(1, int(total_steps / 100))

    lr_candidates = [float(x) for x in args.lr_candidates.split(",")]

    print(f"[AdaLoRA baseline] task={args.task_name}, target_r={args.target_r}, init_r={args.init_r}")
    print(f"[AdaLoRA baseline] total_steps={total_steps}, tinit={tinit}, tfinal={tfinal}, deltaT={deltaT}")
    print(f"[AdaLoRA baseline] LR candidates: {lr_candidates}")

    best_lr, best_score = None, -1.0
    lr_search_log = []

    for lr in lr_candidates:
        print(f"\n--- LR search: trying lr={lr:.2e} ---")
        model = build_model(
            args.task_name, args.target_r, args.init_r,
            tinit=max(1, int(args.search_steps * 0.10)),
            tfinal=max(2, int(args.search_steps * 0.50)),
            deltaT=max(1, int(args.search_steps / 20)),
            lora_alpha=16, lora_dropout=0.1,
            total_step=args.search_steps,
        ).to(device)

        metrics = manual_train_and_eval(
            model, inner_train, inner_dev, tokenizer, compute_metrics,
            metric_key, learning_rate=lr, max_steps=args.search_steps,
            batch_size=16, grad_accum_steps=2, warmup_ratio=0.06,
            label_smoothing=label_smoothing, device=device, seed=args.seed,
            log_every=max(50, args.search_steps // 4),
        )
        score = float(metrics.get(metric_key, -1.0))
        print(f"  lr={lr:.2e} -> inner_dev {metric_name}={score:.4f}")
        lr_search_log.append({"lr": lr, "inner_dev_score": score})

        if score > best_score:
            best_score, best_lr = score, lr

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n=== Best LR from search: {best_lr:.2e} (inner_dev={best_score:.4f}) ===")

    # Final full training with the best LR
    print("\n--- Final training on full train set ---")
    final_model = build_model(
        args.task_name, args.target_r, args.init_r,
        tinit=tinit, tfinal=tfinal, deltaT=deltaT,
        lora_alpha=16, lora_dropout=0.1,
        total_step=total_steps,
    ).to(device)

    if hasattr(final_model, "get_nb_trainable_parameters"):
        trainable, total = final_model.get_nb_trainable_parameters()
    else:
        trainable = sum(p.numel() for p in final_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in final_model.parameters())
    print(f"trainable={trainable:,} ({100*trainable/total:.4f}%), total={total:,}")

    final_metrics = manual_train_and_eval(
        final_model, train_full, official_dev, tokenizer, compute_metrics,
        metric_key, learning_rate=best_lr, max_steps=total_steps,
        batch_size=16, grad_accum_steps=2, warmup_ratio=0.06,
        label_smoothing=label_smoothing, device=device, seed=args.seed,
        log_every=max(200, total_steps // 10),
    )

    final_score = float(final_metrics.get(metric_key, final_metrics.get("eval_accuracy", 0.0)))

    # count actual LoRA-only params (post-pruning AdaLoRA final rank pattern)
    # Note: AdaLoRA's lora_A/lora_B entries are nn.Parameter tensors
    # directly (not nn.Linear modules wrapping a .weight, like standard
    # LoRA), so we must not call .weight on them.
    #
    # Bug fix: AdaLoRA doesn't physically shrink lora_A/lora_B/lora_E when
    # it prunes -- it keeps them at init_r size and masks out pruned rows
    # via a boolean mask stored in rank_pattern (each entry is a list of
    # True/False, one per init_r dimension; False = pruned, contributes
    # nothing). Counting numel() on the full tensors (as the previous
    # version did) reports the pre-pruning init_r-based size regardless of
    # how much was actually pruned. We instead count only the True
    # (surviving) dimensions per module, using rank_pattern, which is the
    # correct "actual effective parameter budget" number.
    #
    # Wrapped in try/except: a bug in this bookkeeping step must never be
    # able to lose an already-completed training run's results again.
    lora_only_params = 0
    try:
        rank_pattern = final_model.peft_config["default"].rank_pattern
        # rank_pattern keys look like "...attention.self.query.lora_E.default"
        # -> one boolean mask per (module, adapter). Each True dimension
        # contributes: 1 row of A (in_features), 1 col of B (out_features),
        # and 1 scalar of E.
        in_features = final_model.config.hidden_size
        out_features = final_model.config.hidden_size
        for key, mask in rank_pattern.items():
            surviving = sum(1 for v in mask if v)
            # A: (r, in_features), B: (out_features, r), E: (r, 1)
            lora_only_params += surviving * (in_features + out_features + 1)
    except Exception as exc:
        print(f"[Warning] rank_pattern-based param counting failed ({exc}); "
              f"falling back to summing full (pre-pruning) tensor sizes.")
        for name, module in final_model.named_modules():
            if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                for adapter in module.lora_A:
                    a_param = module.lora_A[adapter]
                    b_param = module.lora_B[adapter]
                    a_tensor = a_param.weight if hasattr(a_param, "weight") else a_param
                    b_tensor = b_param.weight if hasattr(b_param, "weight") else b_param
                    lora_only_params += a_tensor.numel()
                    lora_only_params += b_tensor.numel()
                    if hasattr(module, "lora_E") and adapter in module.lora_E:
                        e_param = module.lora_E[adapter]
                        e_tensor = e_param.weight if hasattr(e_param, "weight") else e_param
                        lora_only_params += e_tensor.numel()
        if lora_only_params == 0:
            lora_only_params = int(trainable)

    # Diagnostic: show the actual per-module rank after pruning, so we can
    # directly verify the pruning schedule ran (rather than only inferring
    # it from the aggregate param count).
    try:
        rank_pattern = final_model.peft_config["default"].rank_pattern
        print(f"\n[Diagnostic] rank_pattern after training: {rank_pattern}")
    except Exception as exc:
        print(f"\n[Diagnostic] could not read rank_pattern ({exc})")

    payload = {
        "task_name": args.task_name,
        "method": "AdaLoRA (PEFT, same-environment baseline)",
        "seed": args.seed,
        "target_r": args.target_r,
        "init_r": args.init_r,
        "best_lr": best_lr,
        "lr_search_log": lr_search_log,
        "final_metric_key": metric_key,
        "final_score": final_score,
        "final_eval_results": final_metrics,
        "lora_only_params": int(lora_only_params),
        "trainable_params": int(trainable),
    }
    out_path = Path(args.output_dir) / "final_results.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    print(f"\n=== FINAL: {args.task_name} seed={args.seed} ===")
    print(f"final_score={final_score:.4f} ({metric_key})")
    print(f"lora_only_params={lora_only_params:,}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()