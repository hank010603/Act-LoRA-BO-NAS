#!/usr/bin/env python3
"""
Standalone smoke test: does PEFT's AdaLoraConfig work correctly with
RoBERTa-base on RTE, in this environment?

This is deliberately a SEPARATE script from run_bo_nas_v4.16.py -- it does
not touch your existing, working pipeline. It only tests: can we build an
AdaLoRA-wrapped model, train it for a handful of steps, and evaluate it,
without errors.

Usage:
    python test_adalora_compat.py
"""
import numpy as np
import torch
from datasets import load_dataset
import evaluate as hf_evaluate
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from peft import AdaLoraConfig, TaskType, get_peft_model


def main():
    model_name = "roberta-base"
    task = "rte"

    print(f"Loading tokenizer/model for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )

    print("Loading RTE (small subset for smoke test)...")
    raw = load_dataset("glue", "rte")
    train_small = raw["train"].select(range(256))
    dev_small = raw["validation"].select(range(64))

    def preprocess(examples):
        return tokenizer(
            examples["sentence1"],
            examples["sentence2"],
            truncation=True,
            padding="max_length",
            max_length=128,
        )

    train_small = train_small.map(preprocess, batched=True)
    dev_small = dev_small.map(preprocess, batched=True)

    # This is the part we actually want to validate: does AdaLoraConfig
    # build cleanly on this model/target_modules combination.
    print("Building AdaLoRA-wrapped model...")
    config = AdaLoraConfig(
        task_type=TaskType.SEQ_CLS,
        init_r=12,       # starting rank (paper's r' / initial budget)
        target_r=8,      # final rank after pruning (paper's r)
        tinit=20,        # steps before pruning starts
        tfinal=60,        # step after which the budget is frozen
        deltaT=5,         # how often importance scores are re-evaluated
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],  # roberta naming convention
    )

    model = get_peft_model(base_model, config)
    model.print_trainable_parameters()

    metric = hf_evaluate.load("glue", "rte")

    def compute_metrics(pred):
        preds = np.argmax(pred.predictions, axis=1)
        return metric.compute(predictions=preds, references=pred.label_ids)

    print("Setting up a short training run (100 steps)...")
    training_args = TrainingArguments(
        output_dir="/tmp/adalora_smoketest",
        max_steps=100,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=5e-4,
        logging_steps=20,
        save_strategy="no",
        evaluation_strategy="steps",
        eval_steps=50,
        report_to="none",
        no_cuda=not torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_small,
        eval_dataset=dev_small,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
    )

    print("Training...")
    trainer.train()

    print("Evaluating...")
    metrics = trainer.evaluate()
    print("Final metrics:", metrics)

    print("\n=== AdaLoRA SMOKE TEST PASSED ===")
    print("If you saw this line with no traceback above, AdaLoraConfig")
    print("is compatible with your environment and roberta-base + query/value.")


if __name__ == "__main__":
    main()