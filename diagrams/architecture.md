# Small Language Model Lab Diagrams

## System Architecture

```mermaid
flowchart TB
    subgraph Models
        TL[TinyLlama 1.1B]
        PHI[Phi-3-mini 3.8B]
        QW[Qwen2 0.5B]
    end

    subgraph Quantization
        FP16[FP16<br/>Full Precision]
        INT8[INT8<br/>8-bit]
        INT4[INT4/NF4<br/>4-bit]
    end

    subgraph Templates
        CML[ChatML]
        ALP[Alpaca]
        P3[Phi-3]
    end

    subgraph Pipeline
        LOAD[Model Loader] --> QUANT[Quantization Layer]
        QUANT --> INF[Inference Engine]
        TMPL[Template Manager] --> INF
        INF --> OUT[Generated Text<br/>+ Metrics]
    end

    subgraph FineTune[Fine-Tuning]
        DATA[Training Data] --> FORMAT[Data Formatter]
        FORMAT --> LORA[LoRA/QLoRA Adapter]
        LORA --> TRAIN[Trainer]
        TRAIN --> ADAPTER[Saved Adapter]
    end

    Models --> LOAD
    Quantization --> QUANT
    Templates --> TMPL
```

## LoRA Architecture

```mermaid
flowchart LR
    subgraph Original["Original Layer (Frozen)"]
        W["Weight Matrix W<br/>(d × d)"]
    end

    subgraph LoRA["LoRA Adapter (Trainable)"]
        A["Down-project A<br/>(d × r)"]
        B["Up-project B<br/>(r × d)"]
        A --> B
    end

    INPUT[Input x] --> W
    INPUT --> A
    W --> ADD((+))
    B --> |"α/r"| ADD
    ADD --> OUTPUT[Output]

    style Original fill:#fdd
    style LoRA fill:#dfd
```

## Quantization Decision Tree

```mermaid
flowchart TD
    START{Available VRAM?} -->|"> 8 GB"| FP16["FP16<br/>Best quality<br/>~2 GB per 1B params"]
    START -->|"4-8 GB"| INT8["INT8<br/>Minor quality loss<br/>~1 GB per 1B params"]
    START -->|"< 4 GB"| INT4["INT4/NF4<br/>Some quality loss<br/>~0.5 GB per 1B params"]

    FP16 --> USE_FP[Use for: research,<br/>quality evaluation]
    INT8 --> USE_8[Use for: development,<br/>testing, prototyping]
    INT4 --> USE_4[Use for: deployment,<br/>edge devices, fine-tuning with QLoRA]

    style FP16 fill:#bfb
    style INT8 fill:#ffb
    style INT4 fill:#fbb
```
