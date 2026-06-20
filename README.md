# Act-LoRA Informed Bayesian Optimization for Layer-wise LoRA NAS (v4.2)

Act-LoRA BO-NAS v4.2 is a parameter-efficient fine-tuning framework that combines Activation-Guided LoRA (Act-LoRA) and Bayesian Optimization (BO) to automatically discover task-specific layer-wise rank allocations for Transformer models.

Unlike conventional LoRA methods that assign a uniform rank to all layers, the proposed framework first analyzes layer activation statistics to estimate layer importance, then uses Bayesian Optimization to search for optimal rank allocations across lower, middle, and upper Transformer layers. The discovered layer-wise rank pattern is finally injected into the full training stage, enabling efficient adaptation with fewer trainable parameters.

---

## 🌟 Key Features

### Why Not Just Use AdaLoRA?

Traditional AdaLoRA dynamically prunes ranks during training, but several issues arise:

* Rank collapse under short training schedules (<2000 steps)
* PEFT compatibility issues with rank pattern serialization
* Dynamic pruning introduces instability during hyperparameter search
* Search-stage evaluation becomes noisy and difficult to reproduce

This project instead adopts:

1. **Act-LoRA Prior Generation**
2. **Bayesian Optimization Search**
3. **Layer-wise Rank Allocation**
4. **Phase-3 Rank Injection**
5. **Final LoRA Fine-Tuning**

This provides a stable and reproducible NAS pipeline for parameter-efficient fine-tuning.

---

## 📐 Framework Overview

```text
Phase 0: Activation Profiling (Act-LoRA)
└─ Collect layer-wise activation norms

Phase 1: Prior Generation
└─ Generate rank priors from activation statistics

Phase 2: Bayesian Optimization Search
└─ Search:
    - rank allocation
    - learning rate
    - alpha
    - dropout

Phase 3: Layer-wise Rank Injection
└─ Inject discovered rank pattern

Phase 4: Final LoRA Training
└─ Train final model using searched architecture
```

---

## 🔬 Core Contributions

* Activation-guided rank initialization
* Bayesian Optimization for LoRA architecture search
* Layer-wise Transformer rank allocation
* Task-aware rank budget scheduling
* Phase-3 rank pattern injection
* Efficient GLUE benchmark adaptation

---

## 📊 Experimental Results

Model:

```text
microsoft/deberta-v3-base
```

### GLUE Benchmark Results

| Task  | Metric   |  Ours | Baseline | Difference |
| ----- | -------- | ----: | -------: | ---------: |
| SST-2 | Accuracy | 94.95 |    96.00 |      -1.05 |
| QNLI  | Accuracy | 93.45 |    93.70 |      -0.25 |
| MRPC  | F1       | 89.95 |    90.20 |      -0.25 |
| CoLA  | MCC      | 67.49 |    68.50 |      -1.01 |
| RTE   | Accuracy | 82.67 |    87.50 |      -4.83 |

---

## 📈 Layer-wise Rank Patterns

### SST-2

```text
5 / 2 / 8
```

### QNLI

```text
3 / 3 / 6
```

### MRPC

```text
2 / 2 / 11
```

### CoLA

```text
5 / 5 / 9
```

### RTE

```text
12 / 4 / 11
```

---

## 💡 Research Findings

### Observation 1

Across most GLUE tasks, Bayesian Optimization consistently allocates larger LoRA ranks to upper Transformer layers.

```text
Upper Layers > Middle Layers
```

This suggests that task-specific adaptation is concentrated in higher-level semantic representations.

### Observation 2

Activation-guided priors provide a strong initialization signal.

For SST-2:

```text
Prior:
4 / 4 / 8

BO Result:
5 / 2 / 8
```

The searched architecture remains close to the activation-derived prior.

### Observation 3

Low-resource tasks exhibit different behavior.

For RTE:

```text
12 / 4 / 11
```

The optimizer converges to a U-shaped allocation pattern, emphasizing lower and upper layers while aggressively compressing middle layers.

---

## 🚀 Installation

```bash
conda create -n adalora_v4 python=3.10 -y
conda activate adalora_v4

pip install -r requirements.txt
```

---

## 🚀 Run Single Task

```bash
python run_bo_nas_search_v4_2_layerwise_search.py \
  --model_name microsoft/deberta-v3-base \
  --task_name qnli \
  --use_gpu
```

---

## 🚀 Run Multiple Tasks

```bash
chmod +x run_deberta_v4_multi.sh
./run_deberta_v4_multi.sh
```

---

## 📁 Project Structure

```text
Act-LoRA-BO-NAS/
│
├── run_bo_nas_search_v4_2_layerwise_search.py
├── run_deberta_v4_multi.sh
├── README.md
│
├── results/
│   ├── sst2.json
│   ├── qnli.json
│   ├── mrpc.json
│   ├── cola.json
│   └── rte.json
│
└── output/
```

---

## 🔮 Future Work

* Multi-seed statistical evaluation
* MNLI benchmark experiments
* QQP benchmark experiments
* Random Prior vs Act-LoRA Prior ablation study
* Multi-objective Bayesian Optimization
* Dynamic rank allocation during training

---

## 📚 References

AdaLoRA:
https://arxiv.org/abs/2303.10512

Act-LoRA:
https://arxiv.org/abs/2310.11454

LoRA:
https://arxiv.org/abs/2106.09685
