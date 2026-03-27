# Small Language Model Lab

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

Explore running and fine-tuning small language models locally — TinyLlama, Phi-3-mini, and Qwen2 — with quantization comparisons and LoRA/QLoRA fine-tuning.

## Architecture Overview

```mermaid
flowchart TB
    subgraph Models
        TL[TinyLlama 1.1B]
        PHI[Phi-3-mini 3.8B]
        QW[Qwen2 0.5B]
    end

    subgraph Pipeline
        LOAD[Model Loader] --> QUANT[Quantization<br/>FP16 / INT8 / INT4]
        QUANT --> INF[Inference Engine]
        TMPL[Template Manager<br/>ChatML / Alpaca / Phi-3] --> INF
        INF --> OUT[Generated Text + Metrics]
    end

    subgraph FineTune
        DATA[Dataset] --> LORA[LoRA/QLoRA]
        LORA --> TRAIN[Trainer]
        TRAIN --> ADAPTER[Saved Adapter]
    end

    Models --> LOAD
```

## Concept Explanation

**Small language models** (SLMs) with 0.5B-3.8B parameters offer a practical sweet spot for many applications: they run on consumer hardware, fine-tune quickly, and can be deployed at the edge. This lab provides hands-on tools for working with three popular SLMs.

**Quantization** reduces model memory requirements by lowering numeric precision — from 16-bit floating point to 8-bit or 4-bit integers. This enables running larger models on limited hardware with minimal quality loss. We compare FP16, INT8, and INT4 (NF4) quantization using bitsandbytes.

**LoRA (Low-Rank Adaptation)** enables efficient fine-tuning by training only small adapter matrices rather than the full model weights. QLoRA combines LoRA with 4-bit quantization to fine-tune models that would otherwise not fit in memory.

## Prerequisites

- **Python** 3.11+
- **PyTorch** 2.6+ (CPU or CUDA)
- **GPU** recommended but not required (CPU inference is slower)
- ~4 GB disk space for model downloads

## Setup Guide

```bash
git clone <repo-url> && cd small-language-model-lab

python -m venv .venv && source .venv/bin/activate

make setup

cp .env.example .env
# Optional: add HF_TOKEN for gated models

make test
```

## Usage Examples

### Example 1: Run Inference

```bash
make run
```

**Expected output:**
```
Prompt: What is machine learning in one sentence?
Response: Machine learning is a branch of artificial intelligence that enables
computers to learn and improve from experience without being explicitly programmed.

Tokens: 28, Time: 1.45s, Speed: 19.3 tok/s
Model: TinyLlama-1.1B-Chat-v1.0
Memory: 2200 MB
```

### Example 2: Compare Quantization Levels

```bash
python -m examples.quantization_comparison
```

```
  FP16 (no quantization)
  Memory: 2200 MB, Speed: 19.3 tok/s

  INT8
  Memory: 1100 MB, Speed: 22.1 tok/s

  INT4 (NF4)
  Memory: 650 MB, Speed: 25.7 tok/s
```

### Example 3: Benchmark Multiple Models

```bash
make benchmark
```

```
+---------------------------+-------+-------------+----------+-------+
| Model                     | Quant | Memory (MB) | Load (s) | Tok/s |
+---------------------------+-------+-------------+----------+-------+
| TinyLlama-1.1B-Chat-v1.0 | none  | 2200        | 3.2      | 19.3  |
| TinyLlama-1.1B-Chat-v1.0 | int8  | 1100        | 4.1      | 22.1  |
| TinyLlama-1.1B-Chat-v1.0 | int4  | 650         | 3.8      | 25.7  |
| Phi-3-mini-4k-instruct    | none  | 7600        | 8.5      | 12.1  |
| Qwen2-0.5B-Instruct       | none  | 1000        | 2.1      | 32.5  |
+---------------------------+-------+-------------+----------+-------+
```

### Example 4: Fine-Tune with LoRA

```bash
make finetune
```

## LoRA Architecture

```mermaid
flowchart LR
    subgraph Original["Frozen Weights"]
        W["W (d × d)"]
    end
    subgraph LoRA["Trainable Adapter"]
        A["A (d × r)"] --> B["B (r × d)"]
    end
    INPUT[x] --> W
    INPUT --> A
    W --> ADD((+))
    B -->|"α/r"| ADD
    ADD --> OUTPUT[y]
    style Original fill:#fdd
    style LoRA fill:#dfd
```

LoRA trains only ~0.1-1% of total parameters:

| Model | Total Params | LoRA Params | Trainable % |
|-------|-------------|-------------|-------------|
| TinyLlama 1.1B | 1,100M | ~2M | 0.18% |
| Phi-3-mini 3.8B | 3,800M | ~4M | 0.11% |
| Qwen2 0.5B | 500M | ~1M | 0.20% |

## Quantization Decision Tree

```mermaid
flowchart TD
    START{Available VRAM?} -->|> 8GB| FP16[FP16 — Best quality]
    START -->|4-8GB| INT8[INT8 — Minor loss]
    START -->|< 4GB| INT4[INT4 — Some loss]
    FP16 --> Q1[~2 GB per 1B params]
    INT8 --> Q2[~1 GB per 1B params]
    INT4 --> Q3[~0.5 GB per 1B params]
    style FP16 fill:#bfb
    style INT8 fill:#ffb
    style INT4 fill:#fbb
```

## Code Walkthrough

### Model Loading (`src/model_loader.py`)

```python
from src.model_loader import load_model
from src.config import ModelConfig, QuantizationConfig

loaded = load_model(
    ModelConfig(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
    QuantizationConfig(method="int4"),  # FP16, INT8, or INT4
)
print(f"Memory: {loaded.memory_mb:.0f} MB")
```

### Prompt Templates (`src/prompt_templates.py`)

```python
from src.prompt_templates import Message, get_template

template = get_template("chatml")  # or "alpaca", "phi3"
prompt = template.format([
    Message(role="system", content="You are helpful."),
    Message(role="user", content="Hello!"),
])
# <|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>...
```

### Inference (`src/inference.py`)

```python
engine = InferenceEngine(loaded, template_name="chatml")
result = engine.chat("What is Python?")
print(f"{result.text} ({result.tokens_per_second:.1f} tok/s)")
```

### Fine-Tuning (`src/finetune.py`)

```python
from src.finetune import run_finetuning

adapter_path = run_finetuning(use_qlora=True)
# Trains LoRA adapter on sample dataset
# Saves to ./outputs/lora/final_adapter
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | — | Hugging Face token for gated models |
| `DEFAULT_MODEL` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Default model to load |
| `DEVICE` | `auto` | Device: `auto`, `cpu`, `cuda`, `mps` |
| `HF_HOME` | `./models` | Model cache directory |

## Supported Models

| Model | Parameters | Template | Notes |
|-------|-----------|----------|-------|
| TinyLlama 1.1B Chat | 1.1B | ChatML | Fast, good for prototyping |
| Phi-3-mini 4k | 3.8B | Phi-3 | Strong reasoning for size |
| Qwen2 0.5B Instruct | 0.5B | ChatML | Smallest, fastest inference |

## Limitations & Next Steps

**Limitations:**
- No GGUF/llama.cpp integration (Python-only inference)
- Fine-tuning demo uses a tiny dataset (8 examples)
- No evaluation harness for fine-tuned models (e.g., lm-eval)
- Single-GPU only — no distributed training
- No streaming token generation

**Next Steps:**
- Add GGUF support via ctransformers or llama-cpp-python
- Integrate lm-eval-harness for standardized evaluation
- Add multi-GPU support with FSDP
- Implement streaming generation
- Add model merging (TIES, DARE)
- Include speculative decoding for faster inference

## References

- [LoRA: Low-Rank Adaptation of LLMs (Hu et al., 2021)](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314)
- [TinyLlama (Zhang et al., 2024)](https://arxiv.org/abs/2401.02385)
- [Phi-3 Technical Report (Microsoft, 2024)](https://arxiv.org/abs/2404.14219)
- [Qwen2 Technical Report (Alibaba, 2024)](https://arxiv.org/abs/2407.10671)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PEFT Library](https://huggingface.co/docs/peft)
- [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)
