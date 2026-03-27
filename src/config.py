"""Configuration management for the small language model lab."""

import logging
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Supported models and their configurations
MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "tinyllama": {
        "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "template": "chatml",
        "params": "1.1B",
    },
    "phi3-mini": {
        "name": "microsoft/Phi-3-mini-4k-instruct",
        "template": "phi3",
        "params": "3.8B",
    },
    "qwen2-0.5b": {
        "name": "Qwen/Qwen2-0.5B-Instruct",
        "template": "chatml",
        "params": "0.5B",
    },
}


@dataclass
class ModelConfig:
    """Configuration for model loading and inference."""

    model_name: str = field(
        default_factory=lambda: os.getenv("DEFAULT_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    )
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "auto"))
    hf_token: str | None = field(default_factory=lambda: os.getenv("HF_TOKEN"))
    cache_dir: str = field(default_factory=lambda: os.getenv("HF_HOME", "./models"))
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True


@dataclass
class QuantizationConfig:
    """Configuration for model quantization."""

    method: str = "none"  # none, int8, int4
    compute_dtype: str = "float16"
    use_double_quant: bool = True


@dataclass
class FineTuneConfig:
    """Configuration for LoRA/QLoRA fine-tuning."""

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 512
    output_dir: str = "./outputs/lora"


def get_model_config() -> ModelConfig:
    """Return the current model configuration."""
    return ModelConfig()
