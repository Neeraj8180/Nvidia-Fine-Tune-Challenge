# 🧠 NVIDIA Nemotron Reasoning Challenge
### RLHF + SFT Pipeline for Reasoning Optimization

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/HuggingFace-FDEE21?style=for-the-badge&logo=huggingface&logoColor=black)
![Kaggle](https://img.shields.io/badge/Kaggle-035A7D?style=for-the-badge&logo=kaggle&logoColor=white)

An end-to-end training pipeline built for the NVIDIA Nemotron Model Reasoning Challenge, combining **Supervised Fine-Tuning (SFT)** and **GRPO-based Reinforcement Learning** to improve reasoning performance under strict inference constraints.

The project is optimized for:

- Offline Kaggle environments
- RTX PRO 6000 GPUs
- 100 GB VRAM limits
- LoRA rank restrictions (`r=32`)
- Greedy decoding evaluation (`temperature=0.0`)

---

## 🎯 Objective

Improve the reasoning capabilities of **Nemotron-3-Nano-30B** while ensuring:

- High answer accuracy
- Strict output formatting
- Efficient GPU utilization
- Stable training within limited compute budgets

The model is trained to produce reasoning traces inside `<think>` tags and final answers using `\boxed{}` formatting.

---

## ✨ Key Features

### 🔹 Supervised Fine-Tuning (SFT)
- Teaches reasoning structure
- Enforces XML-style output formatting
- Creates a strong initialization for RL training

### 🔹 GRPO Reinforcement Learning
- Multi-objective reward optimization
- Correctness-driven learning
- Format-aware reward shaping
- Conciseness reward to reduce verbose reasoning

### 🔹 Data Distillation
- Filters the most complex samples
- Prioritizes high-information reasoning tasks
- Reduces training time significantly

### 🔹 Offline Training Support
- Precompiled wheel installation
- Air-gapped environment compatibility
- Fast environment bootstrapping

### 🔹 LoRA-Based Fine-Tuning
- Rank-32 adapters
- Memory-efficient training
- Easy deployment and packaging

---

# 🏗️ Pipeline Workflow

```mermaid
flowchart TD

    A[Raw Training Dataset] --> B[Data Filtering & Distillation]

    B --> C[Top Complexity Samples]
    B --> D[SFT Dataset Preparation]

    D --> E[SFT Training]
    E --> F[LoRA Adapter Initialization]

    C --> G[GRPO Reinforcement Learning]
    F --> G

    subgraph Rewards
        H[Correctness Reward]
        I[Format Reward]
        J[Conciseness Reward]
    end

    G --> H
    G --> I
    G --> J

    H --> K[Policy Update]
    I --> K
    J --> K

    K --> L[Final LoRA Adapter]

    L --> M[vLLM Inference]
    M --> N[Greedy Decoding]
    N --> O[Competition Submission]
```

---

## 🛠️ Training Strategy

### Phase 1 — Supervised Fine-Tuning
- Format alignment
- Reasoning structure learning
- LoRA adapter initialization

### Phase 2 — GRPO Optimization
Reward functions:

| Reward Type | Purpose |
|------------|----------|
| Correctness | Encourage correct final answers |
| Format | Enforce `<think>` and `\boxed{}` structure |
| Conciseness | Penalize unnecessary reasoning length |

### Phase 3 — Packaging
- Save trained adapters
- Export tokenizer
- Generate submission artifact

---

## 📊 Results

### Format Compliance
✅ Consistent `<think>` reasoning structure

✅ Reliable `\boxed{}` answer extraction

### Training Efficiency
✅ Reduced training time through complexity-based sample selection

✅ Stable execution within Kaggle runtime constraints

### Deployment Readiness
✅ vLLM compatible

✅ LoRA rank-32 compliant

✅ Competition-ready artifacts

---

## 📦 Output Artifacts

```text
nemotron_reasoning_final/
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

---

## 🚀 Tech Stack

- PyTorch
- Transformers
- TRL
- PEFT
- BitsAndBytes
- Accelerate
- Hugging Face Datasets
- vLLM
- Kaggle

---

## 👨‍💻 Author

**Neeraj Kumar Jha**

AI Engineer focused on:

- Generative AI
- Large Language Models
- RLHF & Reasoning Models
- Retrieval-Augmented Generation (RAG)
- Agentic AI Systems
- Model Context Protocol (MCP)

---

## 📄 License

This project is released under the MIT License.
