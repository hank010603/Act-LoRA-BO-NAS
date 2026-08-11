#!/usr/bin/env python
"""
AdaLoRA + Bayesian Optimization NAS  ── v4.3.2  (Multi-Signal + Verified Layer-wise Rank Injection)
═══════════════════════════════════════════════════════════════════════
v4 vs v3 的三個核心改動：

[改動一]  Task-Aware Rank Budget
  ┌─────────────────────────────────────────────────────────────────┐
  │  不同 task 的資料量與難度差異大，使用同一個 r_budget_total=64   │
  │  會導致 CoLA/QNLI 被過度壓縮。                                  │
  │  改為根據 task 自動覆蓋 budget，小資料集給更大的 rank 預算。    │
  │  同時把 per-layer rank 最小值從 2 提升到 4。                    │
  └─────────────────────────────────────────────────────────────────┘

[改動二]  Task-Aware Epochs / EvalSteps / Label Smoothing
  ┌─────────────────────────────────────────────────────────────────┐
  │  CoLA (8K) 跑 5 epochs 只有 ~1250 steps，嚴重不足。             │
  │  改為小資料集自動增加 epochs（CoLA→20, RTE→20）。               │
  │  搜索階段 eval_steps 也 task-aware，讓 BO 看到收斂的 proxy。    │
  │  CoLA/RTE/MRPC 關閉 label_smoothing（標籤分佈不均時有害）。     │
  └─────────────────────────────────────────────────────────────────┘

[改動三]  相對 Penalty 函數
  ┌─────────────────────────────────────────────────────────────────┐
  │  原本絕對 penalty = params/100K × 0.01，對 294K params ≈ 0.03，│
  │  佔 accuracy 的 3%，導致 BO 過度偏向小 rank（QNLI 壓縮 36%）。 │
  │  改為只懲罰超出 baseline 的超額部分，係數降為 0.05。            │
  └─────────────────────────────────────────────────────────────────┘
"""

import sys, os

os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
os.environ.setdefault("HF_DATASETS_OFFLINE", "0")

loralib_path = os.path.join(os.path.dirname(__file__), 'loralib')
if loralib_path in sys.path:
    sys.path.remove(loralib_path)
if 'loralib' in sys.modules:
    del sys.modules['loralib']

print("=" * 80)
print("🔧 Import Configuration  [v4.3.1 — Multi-Signal + Verified Rank Injection]")
print("=" * 80)

import logging, json, gc
from collections import defaultdict
from datetime import datetime

import torch
import torch.nn as nn
import numpy as np
import evaluate
from torch.utils.data import DataLoader

from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EvalPrediction,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
    set_seed,
    get_cosine_schedule_with_warmup,
)
from transformers.trainer_callback import TrainerControl, TrainerState

try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(f"✅ Optuna: {optuna.__version__}")
except ImportError as e:
    print(f"❌ Optuna not found: {e}"); sys.exit(1)

try:
    from peft import get_peft_model, LoraConfig, AdaLoraConfig, TaskType
    import peft
    print(f"✅ PEFT: {peft.__version__}")
except ImportError as e:
    print(f"❌ PEFT not found: {e}"); sys.exit(1)

from packaging import version as _ver
PEFT_VERSION      = _ver.parse(peft.__version__)
TORCH_VERSION     = _ver.parse(torch.__version__.split("+")[0])
PEFT_HAS_BUG      = PEFT_VERSION < _ver.parse("0.6.0")
TORCH_SVD_UNSAFE  = TORCH_VERSION < _ver.parse("2.0.0")
SAFE_ORTH_REG_WEIGHT = 0.01 if TORCH_SVD_UNSAFE else 0.1

print(f"{'⚠️' if PEFT_HAS_BUG    else '✅'} PEFT Bug Guard : "
      f"{'ACTIVE (peft<0.6.0)' if PEFT_HAS_BUG else 'Not needed'}")
print(f"✅ Orth Reg Weight: {SAFE_ORTH_REG_WEIGHT} "
      f"({'reduced for torch<2.0' if TORCH_SVD_UNSAFE else 'standard'})")
print("=" * 80 + "\n")

logger = logging.getLogger(__name__)

# ═════════════════════════════════════════════════════════════════════════════
# ★ 改動一 & 二：Task-Aware 設定表
# ═════════════════════════════════════════════════════════════════════════════

# 改動一：各 task 的 rank 預算
# 小資料集 / 複雜推理任務給更多 rank，避免過度壓縮
TASK_RANK_BUDGET = {
    "cola":  128,   # 8K 筆，語法判斷需要更高 capacity
    "rte":   128,   # 2.5K 筆
    "mrpc":  96,    # 3.7K 筆
    "stsb":  96,    # 回歸任務
    "qnli":  96,    # 複雜問答推理，不能壓太兇
    "sst2":  64,    # 目前跑得好，維持
    "mnli":  64,
    "qqp":   64,
}

# 改動二A：各 task 的正式訓練 epochs
# 小資料集需要更多 epoch 才能充分收斂
TASK_EPOCHS = {
    "cola":  20,
    "rte":   20,
    "mrpc":  15,
    "stsb":  10,
    "qnli":  8,
    "sst2":  5,
    "mnli":  5,
    "qqp":   5,
}

# 改動二B：各 task 的 BO 搜索 eval_steps
# 小資料集搜索階段也需要更多 steps，否則 BO 看到未收斂的假 fitness
TASK_EVAL_STEPS = {
    "cola":  2000,
    "rte":   2000,
    "mrpc":  1500,
    "stsb":  1200,
    "qnli":  1200,
    "sst2":  800,
    "mnli":  800,
    "qqp":   800,
}

# 改動二C：label smoothing 黑名單
# CoLA 標籤分佈不均 (~70% 正例)，RTE/MRPC 資料太少，smoothing 會干擾邊界學習
NO_LABEL_SMOOTHING_TASKS = {"cola", "rte", "mrpc"}

# 改動三：各 task 的 baseline 參數量（AdaLoRA 論文數字）
TASK_BASELINE_PARAMS = {
    "sst2": 294912, "mnli": 294912, "mrpc": 294912,
    "qqp":  294912, "qnli": 294912, "rte":  294912,
    "cola": 294912, "stsb": 294912,
}

# ─────────────────────────────────────────────────────────────────────────────
# Task helpers
# ─────────────────────────────────────────────────────────────────────────────
task_to_keys = {
    "cola": ("sentence", None),       "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),"qnli": ("question", "sentence"),
    "qqp":  ("question1", "question2"),"rte":  ("sentence1", "sentence2"),
    "sst2": ("sentence", None),        "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

def resolve_target_modules(model_name: str) -> list:
    n = model_name.lower()
    if "deberta-v3" in n or ("deberta" in n and "v3" in n):
        return ["query_proj", "key_proj", "value_proj", "pos_query_proj"]
    if "deberta" in n:
        return ["in_proj", "pos_proj", "pos_q_proj"]
    return ["query", "value"]

def get_num_hidden_layers(model_name: str) -> int:
    if "large" in model_name.lower():
        return 24
    try:
        return AutoConfig.from_pretrained(model_name).num_hidden_layers
    except Exception:
        return 12

def load_tokenizer_with_fallback(model_name: str):
    for use_fast in [True, False]:
        try:
            tok = AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
            print(f"[Tokenizer] Loaded ({'fast' if use_fast else 'slow'})")
            return tok
        except Exception as e:
            print(f"[Tokenizer Warning] {'Fast' if use_fast else 'Slow'} failed: {e}")
    if "deberta" in model_name.lower():
        from transformers import DebertaV2Tokenizer
        tok = DebertaV2Tokenizer.from_pretrained(model_name)
        print("[Tokenizer] Loaded DebertaV2Tokenizer")
        return tok
    raise RuntimeError("Tokenizer loading failed.")

def print_param_summary(model, label: str = "Model"):
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
    else:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in model.parameters())
    ratio = 100.0 * trainable / total if total > 0 else 0.0
    print(f"\n📐 [{label}] Parameter Summary")
    print(f"   Trainable : {trainable:>12,}  ({ratio:.4f}%)")
    print(f"   Total     : {total:>12,}")
    print(f"   Frozen    : {total - trainable:>12,}")
    return trainable, total


# ═════════════════════════════════════════════════════════════════════════════
# ★ Phase 0：Act-LoRA 激活範數測量
# ═════════════════════════════════════════════════════════════════════════════
class ActivationNormMeasurer:
    """
    Act-LoRA 的「體檢」階段。

    做法：
    1. 載入 frozen base model（不加任何 LoRA）
    2. 對少量樣本（預設 256 筆）跑 forward pass
    3. 用 hook 捕捉每一層 attention 輸出的 L2 norm
    4. 對所有樣本取平均，得到每層的「重要性分數」
    5. 根據分數自動分配 rank 建議（high/mid/low）
    """

    def __init__(
        self,
        model_name:      str,
        task_name:       str,
        tokenizer,
        probe_dataset,
        device:          torch.device,
        num_layers:      int,
        n_probe_samples: int  = 256,
        r_budget_total:  int  = 64,
        local_files_only: bool = False,
    ):
        self.model_name       = model_name
        self.task_name        = task_name
        self.tokenizer        = tokenizer
        self.probe_dataset    = probe_dataset
        self.device           = device
        self.num_layers       = num_layers
        self.n_probe_samples  = n_probe_samples
        self.r_budget_total   = r_budget_total
        self.local_files_only = local_files_only

    def _register_hooks(self, model) -> tuple[list, list]:
        hooks   = []
        records = defaultdict(list)

        def make_hook(layer_idx):
            def hook_fn(module, input, output):
                hidden = output[0] if isinstance(output, tuple) else output
                cls_norm = hidden[:, 0, :].norm(dim=-1)
                records[layer_idx].extend(cls_norm.detach().cpu().tolist())
            return hook_fn

        encoder_layers = None
        for attr_path in [
            "deberta.encoder.layer",
            "bert.encoder.layer",
            "roberta.encoder.layer",
            "encoder.layer",
        ]:
            parts = attr_path.split(".")
            obj = model
            try:
                for p in parts:
                    obj = getattr(obj, p)
                if isinstance(obj, nn.ModuleList):
                    encoder_layers = obj
                    break
            except AttributeError:
                continue

        if encoder_layers is None:
            print("[ActLoRA] ⚠️ Cannot locate encoder layers; skipping measurement.")
            return hooks, records

        for idx, layer in enumerate(encoder_layers):
            h = layer.register_forward_hook(make_hook(idx))
            hooks.append(h)

        return hooks, records

    def measure(self) -> dict:
        print("\n" + "=" * 80)
        print("🔬 Phase 0: Act-LoRA Activation Norm Measurement")
        print("=" * 80)
        print(f"  Probe samples : {self.n_probe_samples}")
        print(f"  Num layers    : {self.num_layers}")
        print(f"  Rank budget   : {self.r_budget_total} (total across all layers)")

        is_regression = self.task_name == "stsb"
        num_labels    = 1 if is_regression else (3 if self.task_name == "mnli" else 2)

        cfg   = AutoConfig.from_pretrained(
            self.model_name, num_labels=num_labels,
            local_files_only=self.local_files_only,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, config=cfg,
            local_files_only=self.local_files_only,
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model.to(self.device)

        hooks, records = self._register_hooks(model)

        n = min(self.n_probe_samples, len(self.probe_dataset))
        probe_subset = self.probe_dataset.select(range(n))
        loader = DataLoader(
            probe_subset,
            batch_size  = 32,
            collate_fn  = default_data_collator,
            shuffle     = False,
        )

        VALID_FORWARD_KEYS = {
            "input_ids", "attention_mask", "token_type_ids",
            "position_ids", "inputs_embeds", "labels",
            "output_attentions", "output_hidden_states", "return_dict",
        }
        with torch.no_grad():
            for batch in loader:
                clean_batch = {
                    k: v.to(self.device)
                    for k, v in batch.items()
                    if isinstance(v, torch.Tensor) and k in VALID_FORWARD_KEYS
                }
                try:
                    model(**clean_batch)
                except Exception as e:
                    print(f"[ActLoRA] Forward pass warning: {e}")

        for h in hooks:
            h.remove()

        layer_norms = []
        for i in range(self.num_layers):
            norms_i = records.get(i, [0.0])
            layer_norms.append(float(np.mean(norms_i)))

        del model
        torch.cuda.empty_cache()
        gc.collect()

        norms_arr = np.array(layer_norms)
        if norms_arr.max() > 0:
            norm_ratio = norms_arr / norms_arr.sum()
        else:
            norm_ratio = np.ones(self.num_layers) / self.num_layers

        # ── 改動一延伸：最小 rank 從 2 提升到 4 ──────────────────────────────
        # 防止某層被壓到幾乎無效（rank=2 對複雜任務貢獻極微）
        raw_ranks = norm_ratio * self.r_budget_total
        layer_ranks = np.clip(np.round(raw_ranks).astype(int), 4, 16).tolist()

        boundary_low  = self.num_layers // 3
        boundary_high = (self.num_layers * 2) // 3
        prior_r_bottom = int(round(np.mean(layer_ranks[:boundary_low])))
        prior_r_middle = int(round(np.mean(layer_ranks[boundary_low:boundary_high])))
        prior_r_top    = int(round(np.mean(layer_ranks[boundary_high:])))

        diversity = float(norms_arr.std() / norms_arr.mean()) if norms_arr.mean() > 0 else 0.0

        print(f"\n  Layer-wise Activation Norms (L2, CLS token):")
        for i, (n_val, r_val) in enumerate(zip(layer_norms, layer_ranks)):
            zone = "bot" if i < boundary_low else ("mid" if i < boundary_high else "top")
            bar  = "█" * int(n_val / max(layer_norms) * 20) if max(layer_norms) > 0 else ""
            print(f"    Layer {i:02d} [{zone}] norm={n_val:7.3f}  rank={r_val:2d}  {bar}")

        print(f"\n  Prior Summary:")
        print(f"    r_bottom (layers 0~{boundary_low-1})       : {prior_r_bottom}")
        print(f"    r_middle (layers {boundary_low}~{boundary_high-1})      : {prior_r_middle}")
        print(f"    r_top    (layers {boundary_high}~{self.num_layers-1})     : {prior_r_top}")
        print(f"    Diversity (std/mean)      : {diversity:.4f}")
        if diversity < 0.15:
            print(f"    → Low diversity: BO rank span will be narrowed.")
        else:
            print(f"    → High diversity: BO rank span will be wider.")
        print("=" * 80)

        return {
            "layer_norms":    layer_norms,
            "layer_ranks":    layer_ranks,
            "prior_r_bottom": prior_r_bottom,
            "prior_r_middle": prior_r_middle,
            "prior_r_top":    prior_r_top,
            "diversity":      diversity,
        }



# ═════════════════════════════════════════════════════════════════════════════
# ★ Phase 0+：Multi-Signal Rank Predictor
# ═════════════════════════════════════════════════════════════════════════════
class MultiSignalRankMeasurer:
    """
    Multi-signal layer importance estimator.

    Compared with activation-only Act-LoRA, this module measures three signals:

    1. Activation Norm:
       How large the layer representation is.

    2. Gradient Norm:
       How sensitive the task loss is to this layer's representation.
       This is more task-specific than activation norm.

    3. Attention Entropy:
       How concentrated or dispersed the attention distribution is.
       Lower entropy means more confident / concentrated attention.

    The final importance score is:

        score_l =
            w_act  * norm(activation_l)
          + w_grad * norm(gradient_l)
          + w_attn * norm(1 - entropy_l)

    The score is then converted into a layer-wise rank prior.
    """

    def __init__(
        self,
        model_name: str,
        task_name: str,
        tokenizer,
        probe_dataset,
        device: torch.device,
        num_layers: int,
        n_probe_samples: int = 256,
        r_budget_total: int = 64,
        local_files_only: bool = False,
        w_act: float = 0.4,
        w_grad: float = 0.4,
        w_attn: float = 0.2,
        min_rank: int = 4,
        max_rank: int = 16,
    ):
        self.model_name = model_name
        self.task_name = task_name
        self.tokenizer = tokenizer
        self.probe_dataset = probe_dataset
        self.device = device
        self.num_layers = num_layers
        self.n_probe_samples = n_probe_samples
        self.r_budget_total = r_budget_total
        self.local_files_only = local_files_only
        self.w_act = w_act
        self.w_grad = w_grad
        self.w_attn = w_attn
        self.min_rank = min_rank
        self.max_rank = max_rank

    @staticmethod
    def _minmax_normalize(values, eps: float = 1e-12):
        arr = np.array(values, dtype=np.float64)
        if arr.size == 0:
            return arr
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < eps:
            return np.ones_like(arr) * 0.5
        return (arr - lo) / (hi - lo + eps)

    @staticmethod
    def _safe_mean(xs, default: float = 0.0):
        if not xs:
            return default
        return float(np.mean(xs))

    def _locate_encoder_layers(self, model):
        for attr_path in [
            "deberta.encoder.layer",
            "bert.encoder.layer",
            "roberta.encoder.layer",
            "encoder.layer",
        ]:
            parts = attr_path.split(".")
            obj = model
            try:
                for p in parts:
                    obj = getattr(obj, p)
                if isinstance(obj, nn.ModuleList):
                    return obj
            except AttributeError:
                continue
        return None

    def _register_activation_and_gradient_hooks(self, model):
        hooks = []
        activation_records = defaultdict(list)
        gradient_records = defaultdict(list)

        encoder_layers = self._locate_encoder_layers(model)
        if encoder_layers is None:
            print("[MultiSignal] ⚠️ Cannot locate encoder layers; activation/gradient hooks disabled.")
            return hooks, activation_records, gradient_records

        def make_hook(layer_idx):
            def hook_fn(module, input, output):
                hidden = output[0] if isinstance(output, tuple) else output
                if not isinstance(hidden, torch.Tensor):
                    return

                cls_hidden = hidden[:, 0, :]
                cls_norm = cls_hidden.detach().norm(dim=-1)
                activation_records[layer_idx].extend(cls_norm.cpu().tolist())

                # Record gradient norm w.r.t. layer output.
                # This measures task-loss sensitivity of each layer.
                if hidden.requires_grad:
                    def grad_hook(grad):
                        try:
                            cls_grad = grad[:, 0, :]
                            grad_norm = cls_grad.detach().norm(dim=-1)
                            gradient_records[layer_idx].extend(grad_norm.cpu().tolist())
                        except Exception:
                            pass
                    hidden.register_hook(grad_hook)
            return hook_fn

        for idx, layer in enumerate(encoder_layers):
            hooks.append(layer.register_forward_hook(make_hook(idx)))

        return hooks, activation_records, gradient_records

    def _attention_entropy_from_outputs(self, outputs):
        entropy_records = defaultdict(list)

        attentions = getattr(outputs, "attentions", None)
        if attentions is None:
            return entropy_records

        # attentions: tuple(num_layers) of [batch, heads, seq, seq]
        for layer_idx, attn in enumerate(attentions):
            if attn is None or not isinstance(attn, torch.Tensor):
                continue
            try:
                # Clamp for numerical stability.
                probs = attn.detach().float().clamp_min(1e-12)
                ent = -(probs * probs.log()).sum(dim=-1)  # [B, H, Q]
                ent = ent.mean(dim=(1, 2))                # [B]
                entropy_records[layer_idx].extend(ent.cpu().tolist())
            except Exception:
                continue

        return entropy_records

    def measure(self) -> dict:
        print("\n" + "=" * 80)
        print("🔬 Phase 0: Multi-Signal Layer Importance Measurement")
        print("=" * 80)
        print(f"  Probe samples : {self.n_probe_samples}")
        print(f"  Num layers    : {self.num_layers}")
        print(f"  Rank budget   : {self.r_budget_total}")
        print(f"  Weights       : act={self.w_act}, grad={self.w_grad}, attn={self.w_attn}")

        is_regression = self.task_name == "stsb"
        num_labels = 1 if is_regression else (3 if self.task_name == "mnli" else 2)

        cfg = AutoConfig.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            local_files_only=self.local_files_only,
        )
        cfg.output_attentions = True

        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            config=cfg,
            local_files_only=self.local_files_only,
        )

        # For gradient signal, keep gradients enabled.
        model.train()
        model.to(self.device)

        hooks, activation_records, gradient_records = self._register_activation_and_gradient_hooks(model)

        n = min(self.n_probe_samples, len(self.probe_dataset))
        probe_subset = self.probe_dataset.select(range(n))
        loader = DataLoader(
            probe_subset,
            batch_size=16,
            collate_fn=default_data_collator,
            shuffle=False,
        )

        attention_records_all = defaultdict(list)

        VALID_FORWARD_KEYS = {
            "input_ids", "attention_mask", "token_type_ids",
            "position_ids", "inputs_embeds", "labels",
            "output_attentions", "output_hidden_states", "return_dict",
        }

        for batch in loader:
            model.zero_grad(set_to_none=True)

            clean_batch = {
                k: v.to(self.device)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor) and k in VALID_FORWARD_KEYS
            }
            clean_batch["output_attentions"] = True
            clean_batch["return_dict"] = True

            try:
                outputs = model(**clean_batch)

                batch_entropy_records = self._attention_entropy_from_outputs(outputs)
                for layer_idx, vals in batch_entropy_records.items():
                    attention_records_all[layer_idx].extend(vals)

                loss = getattr(outputs, "loss", None)
                if loss is not None and torch.isfinite(loss):
                    loss.backward()

            except Exception as e:
                print(f"[MultiSignal] Forward/backward warning: {e}")
                continue

        for h in hooks:
            h.remove()

        layer_activation_norms = []
        layer_gradient_norms = []
        layer_attention_entropy = []

        for i in range(self.num_layers):
            layer_activation_norms.append(self._safe_mean(activation_records.get(i, []), 0.0))
            layer_gradient_norms.append(self._safe_mean(gradient_records.get(i, []), 0.0))
            layer_attention_entropy.append(self._safe_mean(attention_records_all.get(i, []), 0.0))

        del model
        torch.cuda.empty_cache()
        gc.collect()

        act_norm = self._minmax_normalize(layer_activation_norms)
        grad_norm = self._minmax_normalize(layer_gradient_norms)

        # Lower entropy means more concentrated attention, so importance is inverse entropy.
        ent_arr = np.array(layer_attention_entropy, dtype=np.float64)
        if np.all(ent_arr == 0):
            attn_importance = np.ones(self.num_layers) * 0.5
        else:
            inv_entropy = ent_arr.max() - ent_arr
            attn_importance = self._minmax_normalize(inv_entropy)

        weight_sum = max(self.w_act + self.w_grad + self.w_attn, 1e-12)
        w_act = self.w_act / weight_sum
        w_grad = self.w_grad / weight_sum
        w_attn = self.w_attn / weight_sum

        importance_scores = (
            w_act * act_norm
            + w_grad * grad_norm
            + w_attn * attn_importance
        )

        # Convert importance score into rank budget.
        if importance_scores.sum() <= 0:
            rank_ratio = np.ones(self.num_layers) / self.num_layers
        else:
            rank_ratio = importance_scores / importance_scores.sum()

        raw_ranks = rank_ratio * self.r_budget_total
        layer_ranks = np.clip(
            np.round(raw_ranks).astype(int),
            self.min_rank,
            self.max_rank,
        ).tolist()

        boundary_low = self.num_layers // 3
        boundary_high = (self.num_layers * 2) // 3

        prior_r_bottom = int(round(np.mean(layer_ranks[:boundary_low])))
        prior_r_middle = int(round(np.mean(layer_ranks[boundary_low:boundary_high])))
        prior_r_top = int(round(np.mean(layer_ranks[boundary_high:])))

        diversity = (
            float(np.std(importance_scores) / (np.mean(importance_scores) + 1e-12))
            if len(importance_scores) > 0 else 0.0
        )

        print("\n  Layer-wise Multi-Signal Importance:")
        for i in range(self.num_layers):
            zone = "bot" if i < boundary_low else ("mid" if i < boundary_high else "top")
            print(
                f"    Layer {i:02d} [{zone}] "
                f"act={layer_activation_norms[i]:8.4f} "
                f"grad={layer_gradient_norms[i]:10.6f} "
                f"entropy={layer_attention_entropy[i]:8.4f} "
                f"score={importance_scores[i]:7.4f} "
                f"rank={layer_ranks[i]:2d}"
            )

        print("\n  Multi-Signal Prior Summary:")
        print(f"    r_bottom : {prior_r_bottom}")
        print(f"    r_middle : {prior_r_middle}")
        print(f"    r_top    : {prior_r_top}")
        print(f"    Diversity: {diversity:.4f}")
        print("=" * 80)

        return {
            "source": "multi_signal",
            "signal_weights": {
                "activation": float(w_act),
                "gradient": float(w_grad),
                "attention_entropy": float(w_attn),
            },
            "layer_norms": layer_activation_norms,
            "layer_gradient_norms": layer_gradient_norms,
            "layer_attention_entropy": layer_attention_entropy,
            "layer_importance_scores": [float(x) for x in importance_scores],
            "layer_ranks": layer_ranks,
            "prior_r_bottom": prior_r_bottom,
            "prior_r_middle": prior_r_middle,
            "prior_r_top": prior_r_top,
            "diversity": diversity,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Rank Pattern builder + PEFT rank-injection verification
# ─────────────────────────────────────────────────────────────────────────────
def canonicalize_peft_module_name(name: str) -> str:
    """
    Convert PEFT-wrapper module names to the names expected by LoraConfig.rank_pattern.

    A temporary PEFT model exposes names such as:
        base_model.model.deberta.encoder.layer.0....

    When LoraConfig is applied to a fresh base model, PEFT matches against:
        deberta.encoder.layer.0....

    If the wrapper prefix is left in place, PEFT silently falls back to the
    global `r` for unmatched modules. Therefore all rank-pattern keys are
    canonicalized before they are stored or injected.
    """
    cleaned = str(name)

    # Repeatedly remove only PEFT wrapper prefixes. Do not strip a plain
    # "model." prefix: some architectures legitimately use it in base names.
    prefixes = ("base_model.model.", "base_model.")
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
                changed = True
                break

    return cleaned


def build_rank_pattern_from_peft_model(
    peft_model, r_bottom: int, r_middle: int, r_top: int, num_layers: int
) -> dict:
    """
    Build a three-zone rank pattern from a temporary PEFT model.

    Returned keys are canonical base-model names, so they can be passed directly
    to LoraConfig(rank_pattern=...) on a freshly created model.
    """
    rank_pattern  = {}
    boundary_low  = num_layers // 3
    boundary_high = (num_layers * 2) // 3

    for name, module in peft_model.named_modules():
        if not (hasattr(module, "lora_E") or hasattr(module, "lora_A")):
            continue

        for layer_idx in range(num_layers):
            matches_layer = any(
                pat in name
                for pat in (
                    f"layer.{layer_idx}.",
                    f"layers.{layer_idx}.",
                    f".{layer_idx}.attention",
                )
            )
            if not matches_layer:
                continue

            if layer_idx < boundary_low:
                rank = r_bottom
            elif layer_idx < boundary_high:
                rank = r_middle
            else:
                rank = r_top

            clean_name = canonicalize_peft_module_name(name)
            rank_pattern[clean_name] = [int(rank)]
            break

    if not rank_pattern:
        print("[rank_pattern] ⚠️ No adapter modules matched; using global target_r.")
    else:
        counts: dict[int, int] = {}
        for value in rank_pattern.values():
            rank = int(value[0] if isinstance(value, (list, tuple)) else value)
            counts[rank] = counts.get(rank, 0) + 1
        print(
            f"[rank_pattern] ✅ {len(rank_pattern)} canonical entries — "
            f"bot={r_bottom}×{counts.get(r_bottom, 0)}, "
            f"mid={r_middle}×{counts.get(r_middle, 0)}, "
            f"top={r_top}×{counts.get(r_top, 0)}"
        )

    return rank_pattern


def normalize_rank_pattern_for_peft(rank_pattern: dict) -> dict:
    """
    Convert internal {module_name: [rank]} records into PEFT's
    {canonical_base_module_name: int_rank} format.

    This function is intentionally defensive: old checkpoints or temporary PEFT
    models may still carry `base_model.model.` prefixes.
    """
    cleaned = {}
    if not rank_pattern:
        return cleaned

    for key, value in rank_pattern.items():
        if isinstance(value, (list, tuple)):
            if not value:
                continue
            rank = int(value[0])
        else:
            rank = int(value)

        if rank <= 0:
            continue

        module_name = canonicalize_peft_module_name(str(key))
        if not module_name:
            continue

        previous_rank = cleaned.get(module_name)
        if previous_rank is not None and previous_rank != rank:
            raise ValueError(
                f"Conflicting ranks for canonical module '{module_name}': "
                f"{previous_rank} vs {rank}"
            )
        cleaned[module_name] = rank

    return cleaned


def summarize_rank_pattern(rank_pattern: dict) -> str:
    """Return a compact string showing how many LoRA modules use each rank."""
    if not rank_pattern:
        return "empty"

    counts = {}
    for value in rank_pattern.values():
        rank = int(value[0] if isinstance(value, (list, tuple)) else value)
        counts[rank] = counts.get(rank, 0) + 1
    return ", ".join(f"r={rank}: {count} modules" for rank, count in sorted(counts.items()))


def verify_lora_rank_pattern(model, planned_rank_pattern: dict, label: str) -> dict:
    """
    Verify that PEFT actually created LoRA A/B matrices with the intended ranks.

    This prevents a silent PEFT fallback to the global `r` when rank-pattern keys
    do not match the fresh base model. It is run in every BO trial and once
    before the final Phase-3 training begins.

    Raises RuntimeError on any mismatch so invalid experiments stop immediately.
    """
    expected = normalize_rank_pattern_for_peft(planned_rank_pattern)
    if not expected:
        raise RuntimeError(f"[{label}] Empty rank_pattern cannot be verified.")

    actual_pattern = {}
    actual_lora_params = 0
    shape_errors = []

    for raw_name, module in model.named_modules():
        lora_a = getattr(module, "lora_A", None)
        lora_b = getattr(module, "lora_B", None)
        if lora_a is None or lora_b is None:
            continue

        adapter_names = set(lora_a.keys()) & set(lora_b.keys())
        if not adapter_names:
            continue

        adapter_name = "default" if "default" in adapter_names else sorted(adapter_names)[0]
        a_weight = lora_a[adapter_name].weight
        b_weight = lora_b[adapter_name].weight

        # LoRA A: [r, in_features], LoRA B: [out_features, r].
        rank_a = int(a_weight.shape[0])
        rank_b = int(b_weight.shape[1])
        canonical_name = canonicalize_peft_module_name(raw_name)

        if rank_a != rank_b:
            shape_errors.append(
                f"{canonical_name}: lora_A rank={rank_a}, lora_B rank={rank_b}"
            )

        actual_pattern[canonical_name] = rank_a
        actual_lora_params += int(a_weight.numel() + b_weight.numel())

    expected_keys = set(expected)
    actual_keys = set(actual_pattern)

    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    mismatched = sorted(
        (
            key,
            expected[key],
            actual_pattern[key],
        )
        for key in expected_keys & actual_keys
        if expected[key] != actual_pattern[key]
    )

    errors = list(shape_errors)
    if missing:
        errors.append("Missing LoRA modules: " + ", ".join(missing[:8]))
    if unexpected:
        errors.append("Unexpected/fallback LoRA modules: " + ", ".join(unexpected[:8]))
    if mismatched:
        preview = ", ".join(
            f"{key} expected r={expected_rank}, got r={actual_rank}"
            for key, expected_rank, actual_rank in mismatched[:8]
        )
        errors.append("Rank mismatches: " + preview)

    if errors:
        details = "\n  - ".join(errors)
        raise RuntimeError(
            f"\n[Rank Verification FAILED: {label}]\n"
            f"  Planned pattern: {summarize_rank_pattern(expected)}\n"
            f"  Actual pattern : {summarize_rank_pattern(actual_pattern)}\n"
            f"  - {details}\n"
            "PEFT did not create the intended layer-wise ranks. "
            "Do not use this experiment result."
        )

    verified = {
        "verified": True,
        "planned_modules": int(len(expected)),
        "actual_modules": int(len(actual_pattern)),
        "lora_params_only": int(actual_lora_params),
        "actual_rank_pattern": {key: int(actual_pattern[key]) for key in sorted(actual_pattern)},
    }

    print(
        f"   [Rank Verify] ✅ {label}: {verified['actual_modules']} modules, "
        f"{summarize_rank_pattern(actual_pattern)}, "
        f"LoRA-only params={actual_lora_params:,}"
    )
    return verified


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────
class PruningException(Exception):
    pass

class OptunaPruningCallback(TrainerCallback):
    def __init__(self, trial: optuna.Trial, metric_key: str = "eval_accuracy"):
        self.trial      = trial
        self.metric_key = metric_key
        self._step      = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return control
        value = metrics.get(self.metric_key)
        if value is None:
            return control
        self.trial.report(value, step=self._step)
        self._step += 1
        if self.trial.should_prune():
            print(f"\n[Optuna] Trial {self.trial.number} pruned "
                  f"at step={self._step}, {self.metric_key}={value:.4f}")
            control.should_training_stop = True
            raise PruningException(f"Pruned at step {self._step}")
        return control

class AdaLoraCallback(TrainerCallback):
    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if model is None:
            return control
        tgt = model
        for attr in ["base_model", "model"]:
            if hasattr(tgt, attr):
                cand = getattr(tgt, attr)
                tgt  = cand.base_model if hasattr(cand, "base_model") else cand
                break
        _safe_update_and_allocate(tgt, state.global_step)
        if state.global_step % 100 == 0 and hasattr(tgt, "update_and_allocate"):
            try:
                total_r = sum(
                    (m.r.get('default', 0) if isinstance(m.r, dict) else m.r)
                    for m in tgt.modules() if hasattr(m, 'r')
                )
                print(f"\n[AdaLoRA] Step {state.global_step}: Total Rank = {total_r}")
            except Exception:
                pass
        return control

def _safe_update_and_allocate(target_model, global_step: int):
    if not hasattr(target_model, "update_and_allocate"):
        return
    try:
        target_model.update_and_allocate(global_step)
    except Exception as e:
        if global_step % 200 == 0:
            print(f"\n[AdaLoRA Warning] update_and_allocate: {e}")
        return

    if PEFT_HAS_BUG:
        fixed = 0
        for name, module in target_model.named_modules():
            if hasattr(module, 'lora_E') and hasattr(module, 'ranknum'):
                try:
                    current_rank = int(module.ranknum.item()
                                       if hasattr(module.ranknum, 'item')
                                       else module.ranknum)
                    if current_rank == 0:
                        for _, param in module.named_parameters():
                            if param.requires_grad:
                                param.requires_grad_(False)
                                fixed += 1
                except Exception:
                    pass
        if fixed > 0 and global_step % 200 == 0:
            print(f"\n[PEFT Bug Patch] Step {global_step}: frozen {fixed} zero-rank params")


class AdaLoraTrainer(Trainer):
    def training_step(self, model, inputs):
        loss = super().training_step(model, inputs)

        tgt = model
        if hasattr(tgt, "module"):     tgt = tgt.module
        if hasattr(tgt, "base_model"): tgt = tgt.base_model
        if hasattr(tgt, "model") and hasattr(tgt.model, "base_model"):
            tgt = tgt.model.base_model
        _safe_update_and_allocate(tgt, self.state.global_step)

        if not torch.isfinite(loss):
            print(f"\n[Safety] Non-finite loss at step {self.state.global_step}; skipping.")
            return loss.detach() * 0.0

        return loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        kw = {"num_items_in_batch": num_items_in_batch} if num_items_in_batch is not None else {}
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kw)
        return (loss, outputs) if return_outputs else loss


# ═════════════════════════════════════════════════════════════════════════════
# ★ Phase 1 + 2：Act-LoRA Informed BO Search
# ═════════════════════════════════════════════════════════════════════════════
class BONASSearch:

    def __init__(
        self,
        model_name:      str,
        task_name:       str,
        tokenizer,
        train_dataset,
        eval_dataset,
        device:          torch.device,
        act_prior:       dict,
        use_adalora:     bool = True,
        n_trials:        int  = 20,
        n_startup:       int  = 5,
        eval_steps:      int  = 800,
        local_files_only: bool = False,
        seed:             int  = 42,
    ):
        self.model_name       = model_name
        self.task_name        = task_name
        self.tokenizer        = tokenizer
        self.train_dataset    = train_dataset
        self.eval_dataset     = eval_dataset
        self.device           = device
        self.act_prior        = act_prior
        self.use_adalora      = use_adalora
        self.n_trials         = n_trials
        self.n_startup        = n_startup
        self.eval_steps       = eval_steps
        self.local_files_only = local_files_only
        self.seed             = seed
        self.target_modules   = resolve_target_modules(model_name)
        self.num_layers       = get_num_hidden_layers(model_name)

        self.metric   = evaluate.load("glue", self.task_name)
        self.history: list[dict] = []
        self.best_score:        float = -float('inf')
        self.best_config:       dict  = {}
        self.best_params:       int   = 0
        self.best_rank_pattern: dict  = {}

        self.bounds = self._compute_search_bounds()

        print(f"[TargetModules] {self.target_modules}")
        print(f"[NumLayers]     {self.num_layers}")
        print(f"[BO Config]     n_trials={n_trials}, n_startup={n_startup}, eval_steps={eval_steps}")
        print(f"[SearchBounds]  r_bottom={self.bounds['r_bot_lo']}~{self.bounds['r_bot_hi']}, "
              f"r_middle={self.bounds['r_mid_lo']}~{self.bounds['r_mid_hi']}, "
              f"r_top={self.bounds['r_top_lo']}~{self.bounds['r_top_hi']}")

    def _compute_search_bounds(self) -> dict:
        p          = self.act_prior
        diversity  = p.get("diversity", 0.3)
        radius     = 4 if diversity >= 0.15 else 2

        def clamp(lo, hi, min_val=2, max_val=16):
            return max(min_val, lo), min(max_val, hi)

        r_bot = p.get("prior_r_bottom", 4)
        r_mid = p.get("prior_r_middle", 6)
        r_top = p.get("prior_r_top",    8)

        r_bot_lo, r_bot_hi = clamp(r_bot - radius, r_bot + radius)
        r_mid_lo, r_mid_hi = clamp(r_mid - radius, r_mid + radius)
        r_top_lo, r_top_hi = clamp(r_top - radius, r_top + radius)

        r_mid_lo = max(r_mid_lo, r_bot_lo)
        r_top_lo = max(r_top_lo, r_mid_lo)

        return {
            "r_bot_lo": r_bot_lo, "r_bot_hi": r_bot_hi,
            "r_mid_lo": r_mid_lo, "r_mid_hi": r_mid_hi,
            "r_top_lo": r_top_lo, "r_top_hi": r_top_hi,
        }

    def _suggest_params(self, trial: optuna.Trial) -> dict:
        b = self.bounds

        r_bottom = trial.suggest_int("target_r_bottom", b["r_bot_lo"], b["r_bot_hi"])
        r_middle = trial.suggest_int("target_r_middle", b["r_mid_lo"], b["r_mid_hi"])
        r_top    = trial.suggest_int("target_r_top",    b["r_top_lo"], b["r_top_hi"])

        min_lora_r = max(r_bottom, r_middle, r_top) + 2
        lora_r     = trial.suggest_int("lora_r", min_lora_r, max(min_lora_r, 16))
        lora_alpha = trial.suggest_int("lora_alpha", 8, 32)
        lr         = trial.suggest_float("learning_rate", 2e-5, 5e-5, log=True)
        tinit_r    = trial.suggest_float("tinit_ratio",  0.20, 0.35)
        tfinal_r   = trial.suggest_float("tfinal_ratio", 0.70, 0.90)
        lora_dropout = trial.suggest_float("lora_dropout", 0.05, 0.20)

        avg_r = int(round((r_bottom + r_middle + r_top) / 3))
        return {
            "lora_r": lora_r, "lora_alpha": lora_alpha,
            "learning_rate": lr, "avg_target_r": avg_r,
            "r_bottom": r_bottom, "r_middle": r_middle, "r_top": r_top,
            "tinit_ratio": tinit_r, "tfinal_ratio": tfinal_r,
            "lora_dropout":    lora_dropout,
            "orth_reg_weight": 0.1,
            "debug_info": (
                f"r={lora_r}, target(bot/mid/top)={r_bottom}/{r_middle}/{r_top}, "
                f"alpha={lora_alpha}, lr={lr:.2e}, "
                f"drop={lora_dropout:.2f}"
            ),
        }

    def _objective(self, trial: optuna.Trial) -> float:
        config = self._suggest_params(trial)
        print(f"\n🔬 Trial {trial.number + 1}/{self.n_trials} | {config['debug_info']}")

        is_regression = self.task_name == "stsb"
        num_labels    = 1 if is_regression else (3 if self.task_name == "mnli" else 2)

        try:
            model_cfg = AutoConfig.from_pretrained(
                self.model_name, num_labels=num_labels,
                finetuning_task=self.task_name,
                local_files_only=self.local_files_only,
            )
            # v4.2 change:
            # Search stage also uses the BO-suggested layer-wise rank_pattern.
            # Previously, BO only trained a uniform-r LoRA and merely recorded
            # r_bottom / r_middle / r_top. That made the search objective
            # inconsistent with Phase 3. Here we first build a temporary PEFT
            # model only to obtain PEFT module names, then recreate a clean model
            # with rank_pattern injected for the actual trial training.
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, config=model_cfg,
                local_files_only=self.local_files_only,
            )
            temp_peft_cfg = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=config["lora_r"],
                lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"],
                target_modules=self.target_modules,
            )
            model = get_peft_model(model, temp_peft_cfg)

            rank_pattern = build_rank_pattern_from_peft_model(
                model, config["r_bottom"], config["r_middle"],
                config["r_top"], self.num_layers,
            )
            search_rank_pattern = normalize_rank_pattern_for_peft(rank_pattern)
            print(f"   [Search] Layer-wise rank_pattern prepared: "
                  f"{summarize_rank_pattern(search_rank_pattern)}")

            del model
            torch.cuda.empty_cache(); gc.collect()

            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, config=model_cfg,
                local_files_only=self.local_files_only,
            )
            search_peft_cfg = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=config["avg_target_r"],  # fallback rank for unmatched modules
                lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"],
                target_modules=self.target_modules,
                rank_pattern=search_rank_pattern if search_rank_pattern else None,
            )
            model = get_peft_model(model, search_peft_cfg)
            search_rank_verification = verify_lora_rank_pattern(
                model,
                search_rank_pattern,
                label=f"Search trial {trial.number + 1}",
            )
            print(f"   [Search] Using verified layer-wise LoRA "
                  f"(fallback_r={config['avg_target_r']}, "
                  f"bot/mid/top={config['r_bottom']}/{config['r_middle']}/{config['r_top']}, "
                  f"drop={config['lora_dropout']:.2f})")

            for name, param in model.named_parameters():
                if "classifier" in name or "score" in name:
                    param.requires_grad = True
                if "pooler" in name:
                    param.requires_grad = False

            trainable_params, total_params = print_param_summary(
                model, f"Trial {trial.number + 1}"
            )
            model.to(self.device)

            metric_key = {
                "stsb": "eval_pearson",
                "cola": "eval_matthews_correlation",
            }.get(self.task_name, "eval_accuracy")

            training_args = TrainingArguments(
                output_dir=f"./bo_temp/{self.task_name}/trial_{trial.number + 1}",
                num_train_epochs=1,
                max_steps=self.eval_steps,
                per_device_train_batch_size=16,
                gradient_accumulation_steps=2,
                per_device_eval_batch_size=64,
                learning_rate=config["learning_rate"],
                logging_steps=100,
                save_strategy="no",
                evaluation_strategy="steps",
                eval_steps=max(100, self.eval_steps // 4),
                report_to="none",
                no_cuda=(self.device.type == "cpu"),
                disable_tqdm=True,
                lr_scheduler_type="cosine",
                warmup_ratio=0.06,
                weight_decay=0.01,
                max_grad_norm=1.0,
                dataloader_num_workers=0,
            )

            classifier_params = []
            adapter_params    = []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if "classifier" in name or "score" in name:
                    classifier_params.append(param)
                else:
                    adapter_params.append(param)

            optimizer_grouped = [
                {"params": adapter_params,    "lr": config["learning_rate"]},
                {"params": classifier_params, "lr": config["learning_rate"] * 15},
            ]
            custom_optimizer = torch.optim.AdamW(optimizer_grouped, weight_decay=0.01)

            total_steps   = self.eval_steps
            warmup_steps  = int(total_steps * 0.06)
            custom_scheduler = get_cosine_schedule_with_warmup(
                custom_optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
            print(f"   [LR] Adapter={config['learning_rate']:.2e}, "
                  f"Classifier={config['learning_rate']*15:.2e}")

            def compute_metrics(p: EvalPrediction):
                preds = (np.squeeze(p.predictions) if is_regression
                         else np.argmax(p.predictions, axis=1))
                return self.metric.compute(predictions=preds, references=p.label_ids)

            callbacks = [OptunaPruningCallback(trial, metric_key=metric_key)]

            trainer = Trainer(
                model=model, args=training_args,
                train_dataset=self.train_dataset, eval_dataset=self.eval_dataset,
                tokenizer=self.tokenizer, data_collator=default_data_collator,
                compute_metrics=compute_metrics, callbacks=callbacks,
                optimizers=(custom_optimizer, custom_scheduler),
            )
            trainer.train()

            try:
                eval_results = trainer.evaluate()
                accuracy = eval_results.get(
                    "eval_pearson"               if self.task_name == "stsb"
                    else "eval_matthews_correlation" if self.task_name == "cola"
                    else "eval_accuracy", 0.0
                )
            except Exception:
                accuracy = 0.0

            # ── 改動三：相對 Penalty 函數 ──────────────────────────────────────
            # 原本：penalty = (trainable_params / 100_000) * 0.01
            # 問題：對 294K params 約為 0.03，佔 accuracy 的 3%，
            #       導致 BO 過度偏向小 rank（QNLI 被壓縮 36%）。
            # 新版：只懲罰超出 baseline 的超額部分，係數降為 0.05。
            baseline_params = TASK_BASELINE_PARAMS.get(self.task_name, 294912)
            excess_ratio    = max(0.0, (trainable_params - baseline_params) / baseline_params)
            penalty         = excess_ratio * 0.05
            fitness         = accuracy - penalty

            print(f"   📊 Acc={accuracy:.4f}, Params={trainable_params:,}, "
                  f"Excess={excess_ratio*100:.1f}%, Penalty={penalty:.4f}, "
                  f"Fitness={fitness:.4f}")

            self.history.append({
                "trial": trial.number + 1, "fitness": fitness,
                "accuracy": accuracy,
                "trainable_params": trainable_params, "total_params": total_params,
                "config": {k: v for k, v in config.items() if k != "debug_info"},
                "rank_pattern": {
                    str(k): (v[0] if isinstance(v, list) else v)
                    for k, v in rank_pattern.items()
                },
                "rank_verification": search_rank_verification,
            })

            if fitness > self.best_score:
                self.best_score        = fitness
                self.best_config       = config
                self.best_params       = trainable_params
                self.best_rank_pattern = rank_pattern
                print(f"   🏆 New best! Fitness={fitness:.4f}")

            del model, trainer
            torch.cuda.empty_cache(); gc.collect()
            return fitness

        except PruningException:
            raise optuna.exceptions.TrialPruned()
        except Exception as e:
            print(f"   ❌ Trial failed: {e}")
            import traceback; traceback.print_exc()
            return -1.0

    def search(self):
        print("\n" + "=" * 80)
        print("🤖 Phase 1+2: Prior-Informed BO Search  [v4.3.2 RankFix + Direct Control]")
        print("=" * 80)

        sampler = TPESampler(
            n_startup_trials=self.n_startup,
            multivariate=True,
            seed=self.seed,
        )
        pruner = MedianPruner(
            n_startup_trials=max(3, self.n_startup),
            n_warmup_steps=2,
        )
        study = optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner
        )

        p        = self.act_prior
        prior_lr = 2e-5

        prior_r_bot = p["prior_r_bottom"]
        prior_r_mid = p["prior_r_middle"]
        prior_r_top = p["prior_r_top"]
        min_r       = max(prior_r_bot, prior_r_mid, prior_r_top) + 2
        prior_init_r = min(max(min_r, 10), 16)
        prior_alpha  = max(prior_init_r, 16)

        warm_start_params = {
            "target_r_bottom": max(self.bounds["r_bot_lo"],
                                   min(prior_r_bot, self.bounds["r_bot_hi"])),
            "target_r_middle": max(self.bounds["r_mid_lo"],
                                   min(prior_r_mid, self.bounds["r_mid_hi"])),
            "target_r_top":    max(self.bounds["r_top_lo"],
                                   min(prior_r_top, self.bounds["r_top_hi"])),
            "lora_r":        prior_init_r,
            "lora_alpha":    prior_alpha,
            "learning_rate": prior_lr,
            "tinit_ratio":   0.25,
            "tfinal_ratio":  0.80,
            "lora_dropout":  0.10,
        }
        study.enqueue_trial(warm_start_params)
        print(f"  [Warm Start] rank prior enqueued as Trial #1:")
        print(f"    r_bottom={warm_start_params['target_r_bottom']}, "
              f"r_middle={warm_start_params['target_r_middle']}, "
              f"r_top={warm_start_params['target_r_top']}, "
              f"init_r={prior_init_r}, alpha={prior_alpha}")
        print("=" * 80)

        study.optimize(
            self._objective,
            n_trials=self.n_trials,
            show_progress_bar=False,
        )

        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        pruned    = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        failed    = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]

        print("\n" + "=" * 80)
        print("📊 BO Search Summary  [v4]")
        print("=" * 80)
        print(f"  Completed: {len(completed)} | Pruned: {len(pruned)} | Failed: {len(failed)}")
        if completed:
            print(f"  Best Fitness: {study.best_value:.4f}")
            print(f"  Best Trial : #{study.best_trial.number + 1}")
            print(f"  Best Params: {study.best_trial.params}")

        if not self.best_config and completed:
            p2 = study.best_trial.params
            rb, rm, rt = (p2.get("target_r_bottom", 4),
                          p2.get("target_r_middle", 6),
                          p2.get("target_r_top", 8))
            self.best_config = {
                "lora_r": p2.get("lora_r", 12), "lora_alpha": p2.get("lora_alpha", 16),
                "learning_rate": p2.get("learning_rate", 3e-5),
                "avg_target_r": int(round((rb + rm + rt) / 3)),
                "r_bottom": rb, "r_middle": rm, "r_top": rt,
                "tinit_ratio":    p2.get("tinit_ratio", 0.2),
                "tfinal_ratio":   p2.get("tfinal_ratio", 0.75),
                "lora_dropout":   p2.get("lora_dropout", 0.1),
                "orth_reg_weight": p2.get("orth_reg_weight", 0.1),
                "debug_info": str(p2),
            }

        return self.best_config, self.best_score, self.best_params, self.best_rank_pattern


# ═════════════════════════════════════════════════════════════════════════════
# Rank-injection smoke test (no dataset, no BO, no training)
# ═════════════════════════════════════════════════════════════════════════════
def run_rank_injection_smoke_test(
    model_name: str,
    task_name: str,
    r_bottom: int,
    r_middle: int,
    r_top: int,
    local_files_only: bool = False,
):
    """
    Build a temporary PEFT model, derive canonical module names, rebuild a clean
    model with LoraConfig(rank_pattern=...), and verify all actual LoRA A/B shapes.

    This is the fastest way to confirm the rank-injection fix. It performs no
    dataset loading, BO trials, forward pass, backward pass, or training.
    """
    if min(r_bottom, r_middle, r_top) <= 0:
        raise ValueError("All rank-check values must be positive.")

    is_regression = task_name == "stsb"
    num_labels = 1 if is_regression else (3 if task_name == "mnli" else 2)
    target_modules = resolve_target_modules(model_name)
    num_layers = get_num_hidden_layers(model_name)
    fallback_r = int(round((r_bottom + r_middle + r_top) / 3))
    init_r = max(r_bottom, r_middle, r_top, fallback_r)

    print("\n" + "=" * 80)
    print("🧪 Rank-Injection Smoke Test (no BO / no training)")
    print("=" * 80)
    print(f"  Model          : {model_name}")
    print(f"  Task           : {task_name}")
    print(f"  Target modules : {target_modules}")
    print(f"  Requested rank : bottom/middle/top = {r_bottom}/{r_middle}/{r_top}")
    print(f"  Fallback rank  : {fallback_r}")

    cfg = AutoConfig.from_pretrained(
        model_name,
        num_labels=num_labels,
        local_files_only=local_files_only,
    )

    temp_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=cfg,
        local_files_only=local_files_only,
    )
    temp_peft_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=init_r,
        lora_alpha=max(init_r, 16),
        lora_dropout=0.0,
        target_modules=target_modules,
    )
    temp_model = get_peft_model(temp_model, temp_peft_cfg)

    internal_pattern = build_rank_pattern_from_peft_model(
        temp_model,
        r_bottom=r_bottom,
        r_middle=r_middle,
        r_top=r_top,
        num_layers=num_layers,
    )
    canonical_pattern = normalize_rank_pattern_for_peft(internal_pattern)
    print(f"  Canonical keys : {list(canonical_pattern.items())[:3]}")

    del temp_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    test_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=cfg,
        local_files_only=local_files_only,
    )
    test_peft_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=fallback_r,
        lora_alpha=max(init_r, 16),
        lora_dropout=0.0,
        target_modules=target_modules,
        rank_pattern=canonical_pattern,
    )
    test_model = get_peft_model(test_model, test_peft_cfg)

    verification = verify_lora_rank_pattern(
        test_model,
        canonical_pattern,
        label="standalone rank-injection smoke test",
    )
    trainable, total = print_param_summary(test_model, "Smoke Test Model")
    print(f"  Verified LoRA-only params : {verification['lora_params_only']:,}")
    print(f"  All trainable params      : {trainable:,}")
    print(f"  Total params              : {total:,}")
    print("✅ Smoke test passed. The rank pattern is truly applied.")
    print("=" * 80)

    del test_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════
def main():
    import argparse
    parser = argparse.ArgumentParser(description="AdaLoRA + Multi-Signal Prior + BO NAS  v4.3.2 RankFix + Direct Control")
    parser.add_argument("--model_name",        type=str,  default="bert-base-uncased")
    parser.add_argument("--task_name",         type=str,  default="sst2")
    parser.add_argument("--use_adalora",       action="store_true", default=False)
    parser.add_argument("--use_lora",          action="store_true", default=False)
    parser.add_argument("--n_trials",          type=int,  default=20)
    parser.add_argument("--n_startup",         type=int,  default=5)
    parser.add_argument("--eval_steps",        type=int,  default=800,
        help="搜索階段每個 trial 最大步數（會被 TASK_EVAL_STEPS 自動覆蓋）")
    parser.add_argument("--n_probe_samples",   type=int,  default=256)
    parser.add_argument("--r_budget_total",    type=int,  default=64,
        help="Act-LoRA rank 預算（會被 TASK_RANK_BUDGET 自動覆蓋）")
    parser.add_argument("--use_gpu",           action="store_true", default=False)
    parser.add_argument("--output_dir",        type=str,  default="./bo_nas_results_v4")
    parser.add_argument("--full_train_epochs", type=int,  default=5,
        help="正式訓練 epoch 數（會被 TASK_EPOCHS 自動覆蓋）")
    parser.add_argument("--seed",              type=int,  default=42)
    parser.add_argument("--local_files_only",  action="store_true", default=False)
    parser.add_argument(
        "--rank_check_only",
        action="store_true",
        default=False,
        help="Only verify PEFT layer-wise rank injection; no dataset, BO, or training.",
    )
    parser.add_argument("--check_r_bottom", type=int, default=4)
    parser.add_argument("--check_r_middle", type=int, default=3)
    parser.add_argument("--check_r_top",    type=int, default=9)
    parser.add_argument(
        "--direct_rank_control",
        action="store_true",
        default=False,
        help="Skip Phase 0 and BO; train one fixed, verified three-zone LoRA rank pattern.",
    )
    parser.add_argument("--direct_r_bottom", type=int, default=None,
                        help="Fixed rank for encoder layers 0-3 when --direct_rank_control is used.")
    parser.add_argument("--direct_r_middle", type=int, default=None,
                        help="Fixed rank for encoder layers 4-7 when --direct_rank_control is used.")
    parser.add_argument("--direct_r_top", type=int, default=None,
                        help="Fixed rank for encoder layers 8-11 when --direct_rank_control is used.")
    parser.add_argument("--direct_lora_alpha", type=int, default=16,
                        help="Fixed LoRA alpha for --direct_rank_control.")
    parser.add_argument("--direct_learning_rate", type=float, default=2e-5,
                        help="Fixed adapter learning rate for --direct_rank_control.")
    parser.add_argument("--direct_lora_dropout", type=float, default=0.10,
                        help="Fixed LoRA dropout for --direct_rank_control.")
    parser.add_argument(
        "--prior_strategy",
        type=str,
        default="multi_signal",
        choices=["activation", "multi_signal"],
        help="Rank prior strategy: activation uses activation norm only; multi_signal uses activation + gradient + attention entropy.",
    )
    parser.add_argument("--signal_w_act",  type=float, default=0.4)
    parser.add_argument("--signal_w_grad", type=float, default=0.4)
    parser.add_argument("--signal_w_attn", type=float, default=0.2)
    args = parser.parse_args()

    if args.use_lora:
        args.use_adalora = False

    if args.direct_rank_control:
        direct_ranks = (
            args.direct_r_bottom,
            args.direct_r_middle,
            args.direct_r_top,
        )
        if any(rank is None for rank in direct_ranks):
            parser.error(
                "--direct_rank_control requires --direct_r_bottom, "
                "--direct_r_middle, and --direct_r_top."
            )
        if any(int(rank) <= 0 for rank in direct_ranks):
            parser.error("All direct ranks must be positive integers.")
        if args.use_adalora:
            parser.error(
                "--direct_rank_control supports fixed LoRA only; "
                "do not add --use_adalora."
            )

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")
    target_modules = resolve_target_modules(args.model_name)
    num_layers     = get_num_hidden_layers(args.model_name)

    print(f"[Device]  {device}")
    print(f"[Modules] {target_modules}")

    if args.rank_check_only:
        run_rank_injection_smoke_test(
            model_name=args.model_name,
            task_name=args.task_name,
            r_bottom=args.check_r_bottom,
            r_middle=args.check_r_middle,
            r_top=args.check_r_top,
            local_files_only=args.local_files_only,
        )
        return

    # ── 改動一：Task-Aware Rank Budget ──────────────────────────────────────
    if args.task_name in TASK_RANK_BUDGET:
        original_budget = args.r_budget_total
        args.r_budget_total = TASK_RANK_BUDGET[args.task_name]
        print(f"\n[Task-Aware Budget] {args.task_name}: "
              f"r_budget_total {original_budget} → {args.r_budget_total}")

    # ── 改動二A：Task-Aware Full Train Epochs ───────────────────────────────
    if args.task_name in TASK_EPOCHS:
        original_epochs = args.full_train_epochs
        args.full_train_epochs = TASK_EPOCHS[args.task_name]
        print(f"[Task-Aware Epochs] {args.task_name}: "
              f"full_train_epochs {original_epochs} → {args.full_train_epochs}")

    # ── 改動二B：Task-Aware BO EvalSteps ────────────────────────────────────
    if args.task_name in TASK_EVAL_STEPS:
        original_eval_steps = args.eval_steps
        args.eval_steps = TASK_EVAL_STEPS[args.task_name]
        print(f"[Task-Aware EvalSteps] {args.task_name}: "
              f"eval_steps {original_eval_steps} → {args.eval_steps}")

    # ── 改動二C：Task-Aware Label Smoothing ─────────────────────────────────
    use_label_smoothing = args.task_name not in NO_LABEL_SMOOTHING_TASKS
    print(f"[Label Smoothing] {args.task_name}: "
          f"{'0.1 (enabled)' if use_label_smoothing else '0.0 (disabled — small/imbalanced task)'}")

    # ── 載入資料集與 tokenizer ────────────────────────────────────────────────
    print("\n📂 Loading dataset...")
    raw_datasets = load_dataset("glue", args.task_name)
    tokenizer    = load_tokenizer_with_fallback(args.model_name)

    s1_key, s2_key = task_to_keys[args.task_name]
    def preprocess(examples):
        tup = ((examples[s1_key],) if s2_key is None
               else (examples[s1_key], examples[s2_key]))
        return tokenizer(*tup, truncation=True, padding="max_length", max_length=128)

    raw_datasets = raw_datasets.map(preprocess, batched=True)
    val_key      = "validation_matched" if args.task_name == "mnli" else "validation"

    train_subset = raw_datasets["train"].select(range(min(30000, len(raw_datasets["train"]))))
    eval_subset  = raw_datasets[val_key].select(range(min(5000,  len(raw_datasets[val_key]))))
    print(f"Train subset: {len(train_subset)}, Eval subset: {len(eval_subset)}")

    # ════════════════════════════════════════════════════════════════════════
    # Phase 0：Rank prior measurement (or fixed direct-control ranks)
    # ════════════════════════════════════════════════════════════════════════
    if args.direct_rank_control:
        direct_total_rank = (num_layers // 3) * (
            int(args.direct_r_bottom)
            + int(args.direct_r_middle)
            + int(args.direct_r_top)
        )
        act_prior = {
            "source": "direct_rank_control",
            "signal_weights": None,
            "layer_norms": [],
            "layer_gradient_norms": [],
            "layer_attention_entropy": [],
            "layer_importance_scores": [],
            "layer_ranks": [],
            "prior_r_bottom": int(args.direct_r_bottom),
            "prior_r_middle": int(args.direct_r_middle),
            "prior_r_top": int(args.direct_r_top),
            "diversity": 0.0,
            "note": (
                "Fixed control configuration. Phase 0 prior measurement and "
                "Bayesian optimization were intentionally skipped."
            ),
        }
        print("\n" + "=" * 80)
        print("🧪 Direct Rank-Control Mode (no Phase 0 / no BO)")
        print("=" * 80)
        print(
            f"  Fixed rank pattern : "
            f"{args.direct_r_bottom}/{args.direct_r_middle}/{args.direct_r_top}"
        )
        print(f"  Layer-rank total   : {direct_total_rank}")
        print(f"  Target budget      : {args.r_budget_total}")
        if direct_total_rank != args.r_budget_total:
            print(
                "  ⚠️ Warning: direct pattern total differs from r_budget_total. "
                "This is allowed, but it is not a parameter-matched control."
            )
        print(
            f"  Fixed hyperparams  : alpha={args.direct_lora_alpha}, "
            f"lr={args.direct_learning_rate:.2e}, "
            f"dropout={args.direct_lora_dropout:.2f}"
        )
        print("=" * 80)
    else:
        if args.prior_strategy == "multi_signal":
            measurer = MultiSignalRankMeasurer(
                model_name       = args.model_name,
                task_name        = args.task_name,
                tokenizer        = tokenizer,
                probe_dataset    = train_subset,
                device           = device,
                num_layers       = num_layers,
                n_probe_samples  = args.n_probe_samples,
                r_budget_total   = args.r_budget_total,
                local_files_only = args.local_files_only,
                w_act            = args.signal_w_act,
                w_grad           = args.signal_w_grad,
                w_attn           = args.signal_w_attn,
            )
        else:
            measurer = ActivationNormMeasurer(
                model_name       = args.model_name,
                task_name        = args.task_name,
                tokenizer        = tokenizer,
                probe_dataset    = train_subset,
                device           = device,
                num_layers       = num_layers,
                n_probe_samples  = args.n_probe_samples,
                r_budget_total   = args.r_budget_total,
                local_files_only = args.local_files_only,
            )
        act_prior = measurer.measure()
        if "source" not in act_prior:
            act_prior["source"] = args.prior_strategy

    with open(os.path.join(args.output_dir, "act_prior.json"), "w") as f:
        json.dump(act_prior, f, indent=2)
    print(f"\n💾 Rank prior saved to {args.output_dir}/act_prior.json")

    # ════════════════════════════════════════════════════════════════════════
    # Phase 1+2：BO search, or a fixed direct-control rank pattern
    # ════════════════════════════════════════════════════════════════════════
    if args.direct_rank_control:
        is_regression_direct = args.task_name == "stsb"
        num_labels_direct = 1 if is_regression_direct else (
            3 if args.task_name == "mnli" else 2
        )
        direct_cfg = AutoConfig.from_pretrained(
            args.model_name,
            num_labels=num_labels_direct,
            local_files_only=args.local_files_only,
        )
        temp_model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            config=direct_cfg,
            local_files_only=args.local_files_only,
        )
        temp_peft_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=max(
                int(args.direct_r_bottom),
                int(args.direct_r_middle),
                int(args.direct_r_top),
            ),
            lora_alpha=int(args.direct_lora_alpha),
            lora_dropout=float(args.direct_lora_dropout),
            target_modules=target_modules,
        )
        temp_model = get_peft_model(temp_model, temp_peft_cfg)
        best_rank_pattern = build_rank_pattern_from_peft_model(
            temp_model,
            int(args.direct_r_bottom),
            int(args.direct_r_middle),
            int(args.direct_r_top),
            num_layers,
        )
        if not best_rank_pattern:
            raise RuntimeError("Direct rank-control failed to build a rank_pattern.")
        del temp_model
        torch.cuda.empty_cache()
        gc.collect()

        avg_r = int(round((
            int(args.direct_r_bottom)
            + int(args.direct_r_middle)
            + int(args.direct_r_top)
        ) / 3.0))
        best_config = {
            "lora_r": max(
                int(args.direct_r_bottom),
                int(args.direct_r_middle),
                int(args.direct_r_top),
            ),
            "lora_alpha": int(args.direct_lora_alpha),
            "learning_rate": float(args.direct_learning_rate),
            "avg_target_r": avg_r,
            "r_bottom": int(args.direct_r_bottom),
            "r_middle": int(args.direct_r_middle),
            "r_top": int(args.direct_r_top),
            "tinit_ratio": 0.0,
            "tfinal_ratio": 0.0,
            "lora_dropout": float(args.direct_lora_dropout),
            "orth_reg_weight": 0.0,
            "debug_info": (
                "direct-control "
                f"target(bot/mid/top)="
                f"{args.direct_r_bottom}/{args.direct_r_middle}/{args.direct_r_top}, "
                f"alpha={args.direct_lora_alpha}, "
                f"lr={args.direct_learning_rate:.2e}, "
                f"drop={args.direct_lora_dropout:.2f}"
            ),
        }
        best_score = None
        best_search_params = 0
        search_history = []
        print("\n[Direct Control] BO skipped. Using fixed verified rank pattern:")
        print(f"  {summarize_rank_pattern(best_rank_pattern)}")
    else:
        searcher = BONASSearch(
            model_name       = args.model_name,
            task_name        = args.task_name,
            tokenizer        = tokenizer,
            train_dataset    = train_subset,
            eval_dataset     = eval_subset,
            device           = device,
            act_prior        = act_prior,
            use_adalora      = args.use_adalora,
            n_trials         = args.n_trials,
            n_startup        = args.n_startup,
            eval_steps       = args.eval_steps,
            local_files_only = args.local_files_only,
            seed             = args.seed,
        )
        best_config, best_score, best_search_params, best_rank_pattern = searcher.search()
        search_history = searcher.history

    with open(os.path.join(args.output_dir, "search_results.json"), "w") as f:
        json.dump({
            "mode": "direct_rank_control" if args.direct_rank_control else "bo_search",
            "best_config":       best_config,
            "best_score":        best_score,
            "best_params_count": best_search_params,
            "best_rank_pattern": {
                str(k): (v[0] if isinstance(v, list) else v)
                for k, v in best_rank_pattern.items()
            },
            "act_prior":  act_prior,
            "history":    search_history,
            "args":       vars(args),
        }, f, indent=2, default=str)
    print(f"\n💾 Search/control results saved to {args.output_dir}/search_results.json")

    # ════════════════════════════════════════════════════════════════════════
    # Phase 3：正式訓練
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("🚀 Phase 3: Full Training with Best Configuration  [v4.3.2 RankFix + Direct Control]")
    print("=" * 80)

    is_regression = args.task_name == "stsb"
    num_labels    = 1 if is_regression else (3 if args.task_name == "mnli" else 2)

    cfg   = AutoConfig.from_pretrained(args.model_name, num_labels=num_labels,
                                       local_files_only=args.local_files_only)

    train_batch_size = 16
    steps_per_epoch  = len(raw_datasets["train"]) // (train_batch_size * 2)
    total_step       = steps_per_epoch * args.full_train_epochs   # ← 已被改動二A覆蓋
    print(f"Full training steps : {total_step} ({args.full_train_epochs} epochs)")
    print(f"Best rank pattern   : {len(best_rank_pattern)} entries")

    print(f"\n[Phase 3] Full training with best config:")
    print(f"  lr={best_config['learning_rate']:.2e}, "
          f"r_bottom={best_config['r_bottom']}, "
          f"r_middle={best_config['r_middle']}, "
          f"r_top={best_config['r_top']}, "
          f"alpha={best_config['lora_alpha']}")

    avg_r        = best_config.get("avg_target_r", best_config["lora_r"])
    best_dropout = best_config.get("lora_dropout", 0.1)
    phase3_rank_pattern = {}
    phase3_rank_verification = {
        "verified": False,
        "reason": "AdaLoRA mode does not use fixed LoRA rank_pattern injection.",
    }

    if args.use_adalora:
        tinit_full  = max(200, min(int(total_step * best_config["tinit_ratio"]), total_step // 3))
        tfinal_full = max(tinit_full + 100,
                          min(int(total_step * best_config["tfinal_ratio"]), total_step - 100))

        peft_config = AdaLoraConfig(
            task_type       = TaskType.SEQ_CLS,
            lora_alpha      = best_config["lora_alpha"],
            lora_dropout    = best_dropout,
            target_modules  = target_modules,
            init_r          = best_config["lora_r"],
            target_r        = avg_r,
            total_step      = total_step,
            tinit           = tinit_full,
            tfinal          = tfinal_full,
            deltaT          = 10,
            orth_reg_weight = SAFE_ORTH_REG_WEIGHT,
        )
        callbacks    = [AdaLoraCallback()]
        TrainerClass = AdaLoraTrainer

        print(f"[Phase 3] AdaLoRA: init_r={best_config['lora_r']}, target_r={avg_r}, "
              f"dropout={best_dropout:.2f}, orth_reg={SAFE_ORTH_REG_WEIGHT}")
        print(f"[Phase 3] tinit={tinit_full}, tfinal={tfinal_full}")
    else:
        # ★ v4.1 change: really inject the BO-discovered layer-wise rank pattern
        # into the final LoRA training. Previously Phase 3 only used avg_r, so the
        # final model was not a true layer-wise LoRA allocation.
        phase3_rank_pattern = normalize_rank_pattern_for_peft(best_rank_pattern)

        if phase3_rank_pattern:
            peft_config = LoraConfig(
                task_type      = TaskType.SEQ_CLS,
                r              = avg_r,  # fallback rank for any unmatched module
                lora_alpha     = best_config["lora_alpha"],
                lora_dropout   = best_dropout,
                target_modules = target_modules,
                rank_pattern   = phase3_rank_pattern,
            )
            print(f"[Phase 3] LoRA Layer-wise rank_pattern injected")
            print(f"[Phase 3] Rank Pattern Summary: {summarize_rank_pattern(phase3_rank_pattern)}")
            print(f"[Phase 3] Canonical key sample: {list(phase3_rank_pattern.items())[:3]}")
        else:
            peft_config = LoraConfig(
                task_type      = TaskType.SEQ_CLS,
                r              = avg_r,
                lora_alpha     = best_config["lora_alpha"],
                lora_dropout   = best_dropout,
                target_modules = target_modules,
            )
            print(f"[Phase 3] ⚠️ Empty rank_pattern; fallback to uniform LoRA r={avg_r}")

        callbacks    = []
        TrainerClass = Trainer
        print(f"[Phase 3] LoRA: fallback_r={avg_r}, alpha={best_config['lora_alpha']}, "
              f"dropout={best_dropout:.2f}")

    print(f"[Phase 3] Prior + BO informed rank: "
          f"bot={best_config['r_bottom']}, mid={best_config['r_middle']}, "
          f"top={best_config['r_top']} → fallback_avg={avg_r}")
    print(f"[Phase 3] ✅ rank_pattern is injected for LoRA final training when available")
    print(f"[Phase 3] 🔒 Actual LoRA A/B shapes will be verified before training starts.")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, config=cfg, local_files_only=args.local_files_only
    )
    model = get_peft_model(model, peft_config)
    print(f"✅ PEFT model built")

    if not args.use_adalora:
        phase3_rank_verification = verify_lora_rank_pattern(
            model,
            phase3_rank_pattern,
            label="Phase 3 final model",
        )

    for name, param in model.named_parameters():
        if "classifier" in name or "score" in name:
            param.requires_grad = True
        if "pooler" in name:
            param.requires_grad = False

    full_trainable, full_total = print_param_summary(model, "Full Training (before)")
    model.to(device)

    task_metric_map = {
        "sst2": ("accuracy",             "eval_accuracy"),
        "mnli": ("accuracy",             "eval_accuracy"),
        "mrpc": ("f1",                   "eval_f1"),
        "qqp":  ("f1",                   "eval_f1"),
        "qnli": ("accuracy",             "eval_accuracy"),
        "rte":  ("accuracy",             "eval_accuracy"),
        "cola": ("matthews_correlation", "eval_matthews_correlation"),
        "stsb": ("pearson",              "eval_pearson"),
    }
    best_metric_name, best_metric_key = task_metric_map.get(
        args.task_name, ("accuracy", "eval_accuracy")
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.full_train_epochs,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=64,
        learning_rate=best_config["learning_rate"],
        logging_steps=200,
        save_strategy="no",
        evaluation_strategy="epoch",
        report_to="none",
        no_cuda=(device.type == "cpu"),
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        load_best_model_at_end=False,
        weight_decay=0.01,
        max_grad_norm=1.0,
        dataloader_num_workers=0,
        # ── 改動二C：Task-Aware Label Smoothing ─────────────────────────────
        # CoLA/RTE/MRPC 關閉：標籤分佈不均或資料量太少，smoothing 會干擾邊界學習
        # 其他 task 維持 0.1 幫助泛化
        label_smoothing_factor=0.1 if use_label_smoothing else 0.0,
    )

    full_cls_params = []
    full_ada_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "classifier" in name or "score" in name:
            full_cls_params.append(param)
        else:
            full_ada_params.append(param)

    full_optimizer_grouped = [
        {"params": full_ada_params, "lr": best_config["learning_rate"]},
        {"params": full_cls_params, "lr": best_config["learning_rate"] * 15},
    ]
    full_optimizer = torch.optim.AdamW(full_optimizer_grouped, weight_decay=0.01)
    full_total_steps  = total_step
    full_warmup_steps = int(full_total_steps * 0.06)
    full_scheduler = get_cosine_schedule_with_warmup(
        full_optimizer,
        num_warmup_steps=full_warmup_steps,
        num_training_steps=full_total_steps,
    )
    print(f"[LR] Adapter={best_config['learning_rate']:.2e}, "
          f"Classifier={best_config['learning_rate']*15:.2e}")

    metric_full = evaluate.load("glue", args.task_name)
    def compute_metrics_full(p: EvalPrediction):
        preds = (p.predictions.flatten() if is_regression
                 else np.argmax(p.predictions, axis=1))
        return metric_full.compute(predictions=preds, references=p.label_ids)

    trainer = TrainerClass(
        model=model, args=training_args,
        train_dataset=raw_datasets["train"], eval_dataset=raw_datasets[val_key],
        tokenizer=tokenizer, data_collator=default_data_collator,
        compute_metrics=compute_metrics_full, callbacks=callbacks,
        optimizers=(full_optimizer, full_scheduler),
    )

    print("▶️  Starting full training...")
    trainer.train()
    eval_results = trainer.evaluate()

    post_trainable, post_total = print_param_summary(
        model, "Full Training (after)"
    )
    print(f"\n🎯 Final Evaluation: {eval_results}")

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    TASK_BASELINES = {
        "sst2": (0.960, 294912),
        "mnli": (0.899, 294912),
        "mrpc": (0.902, 294912),
        "qqp":  (0.921, 294912),
        "qnli": (0.937, 294912),
        "rte":  (0.875, 294912),
        "cola": (0.685, 294912),
        "stsb": (0.922, 294912),
    }
    baseline_acc, baseline_params = TASK_BASELINES.get(
        args.task_name, (0.927, 294912)
    )
    final_acc = eval_results.get(
        best_metric_key,
        eval_results.get("eval_accuracy", 0)
    )

    print("\n" + "=" * 80)
    print("📊 Final Benchmark Report  [v4.3.1 — Verified Layer-wise Multi-Signal LoRA]")
    print("=" * 80)
    print(f"Best Config         : {best_config['debug_info']}")
    if args.direct_rank_control:
        print("BO Trials           : skipped (direct rank-control mode)")
    else:
        print(f"BO Trials           : {args.n_trials} (startup={args.n_startup})")
    print(f"Rank Prior          : bot={act_prior['prior_r_bottom']}, "
          f"mid={act_prior['prior_r_middle']}, top={act_prior['prior_r_top']}, "
          f"diversity={act_prior['diversity']:.3f}")
    print(f"Best lora_dropout   : {best_config.get('lora_dropout', 0.1):.2f}")
    print(f"Phase 3 Mode        : {'AdaLoRA' if args.use_adalora else 'LoRA'}")
    print()

    # v4 改動摘要
    print(f"📋 v4 Task-Aware Settings Applied:")
    print(f"   r_budget_total    : {args.r_budget_total} "
          f"(TASK_RANK_BUDGET[{args.task_name}])")
    print(f"   full_train_epochs : {args.full_train_epochs} "
          f"(TASK_EPOCHS[{args.task_name}])")
    print(f"   eval_steps (BO)   : {args.eval_steps} "
          f"(TASK_EVAL_STEPS[{args.task_name}])")
    print(f"   label_smoothing   : {0.1 if use_label_smoothing else 0.0} "
          f"({'enabled' if use_label_smoothing else 'disabled for imbalanced/small task'})")
    print()

    print(f"✅ Final Accuracy   : {final_acc:.4f}")
    print(f"ℹ️ Baseline Accuracy: {baseline_acc:.4f}  "
          f"(diff: {(final_acc - baseline_acc)*100:+.2f}%)")

    # Save final evaluation so the result is recoverable even if SSH / VS Code terminal closes.
    final_results = {
        "task_name": args.task_name,
        "model_name": args.model_name,
        "phase3_mode": "AdaLoRA" if args.use_adalora else "LoRA",
        "final_eval_results": eval_results,
        "final_metric_key": best_metric_key,
        "final_accuracy": float(final_acc),
        "best_config": best_config,
        "act_prior": act_prior,
        "phase3_rank_pattern_injected": bool((not args.use_adalora) and phase3_rank_pattern),
        "phase3_rank_pattern_summary": summarize_rank_pattern(phase3_rank_pattern),
        "phase3_rank_pattern": {
            str(k): int(v) for k, v in phase3_rank_pattern.items()
        },
        "phase3_rank_verification": phase3_rank_verification,
        "trainable_before": int(full_trainable),
        "trainable_after": int(post_trainable),
        "total_params": int(post_total),
        "bo_search_best_params": (
            int(post_trainable) if args.direct_rank_control else int(best_search_params)
        ),
        "baseline_accuracy": float(baseline_acc),
        "baseline_params": int(baseline_params),
        "accuracy_diff": float(final_acc - baseline_acc),
        "param_diff": int(post_trainable - baseline_params),
        "args": vars(args),
    }
    final_path = os.path.join(args.output_dir, "final_results.json")
    with open(final_path, "w") as f:
        json.dump(final_results, f, indent=2, default=str)
    print(f"💾 Final results saved to {final_path}")

    print()
    print(f"📐 Parameter Summary:")
    print(f"   Trainable (before): {full_trainable:>12,}  "
          f"({100.0*full_trainable/full_total:.4f}%)")
    print(f"   Trainable (after) : {post_trainable:>12,}")
    print(f"   Total             : {post_total:>12,}")
    if args.direct_rank_control:
        print(f"   Direct control    : {post_trainable:>12,}")
    else:
        print(f"   BO Search best    : {best_search_params:>12,}")
    print(f"   Baseline          : {baseline_params:>12,}")
    print()
    param_diff = post_trainable - baseline_params
    if param_diff < 0:
        eff = final_acc / (post_trainable / 1000)
        print(f"🏆 Param Saving : {abs(param_diff):,} "
              f"({abs(param_diff)/baseline_params*100:.2f}%) LESS than baseline")
        print(f"💡 Efficiency   : {eff:.6f} (Acc / 1K trainable params)")
    else:
        print(f"⚠️ Param vs Baseline: +{param_diff:,} "
              f"({param_diff/baseline_params*100:.2f}%) MORE")
    print("=" * 80)


if __name__ == "__main__":
    main()