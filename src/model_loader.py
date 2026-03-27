"""Model loading utilities with quantization support."""

import logging
import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import ModelConfig, QuantizationConfig

logger = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    """A loaded model with its tokenizer and metadata."""

    model: Any  # transformers model
    tokenizer: Any  # transformers tokenizer
    model_name: str
    quantization: str
    device: str
    load_time_seconds: float
    memory_mb: float


def get_device(device_str: str) -> str:
    """Resolve the device string to an actual device."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device_str


def get_quantization_config(quant_config: QuantizationConfig) -> BitsAndBytesConfig | None:
    """Create a BitsAndBytesConfig from our QuantizationConfig."""
    if quant_config.method == "none":
        return None

    compute_dtype = getattr(torch, quant_config.compute_dtype, torch.float16)

    if quant_config.method == "int8":
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
        )
    elif quant_config.method == "int4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=quant_config.use_double_quant,
            bnb_4bit_quant_type="nf4",
        )
    else:
        raise ValueError(f"Unknown quantization method: {quant_config.method}")


def load_model(
    model_config: ModelConfig,
    quant_config: QuantizationConfig | None = None,
) -> LoadedModel:
    """Load a model with optional quantization.

    Args:
        model_config: Model configuration (name, device, etc.)
        quant_config: Optional quantization settings.

    Returns:
        LoadedModel with model, tokenizer, and metadata.
    """
    device = get_device(model_config.device)
    quant_config = quant_config or QuantizationConfig()

    logger.info(
        "Loading %s on %s (quantization=%s)",
        model_config.model_name,
        device,
        quant_config.method,
    )

    start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name,
        cache_dir=model_config.cache_dir,
        token=model_config.hf_token,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = get_quantization_config(quant_config)

    model_kwargs: dict[str, Any] = {
        "cache_dir": model_config.cache_dir,
        "token": model_config.hf_token,
        "trust_remote_code": True,
    }

    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    elif device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name,
        **model_kwargs,
    )

    if bnb_config is None and device != "cuda":
        model = model.to(device)

    load_time = time.perf_counter() - start
    memory_mb = _estimate_memory(model)

    logger.info("Model loaded in %.1fs (%.0f MB)", load_time, memory_mb)

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        model_name=model_config.model_name,
        quantization=quant_config.method,
        device=device,
        load_time_seconds=load_time,
        memory_mb=memory_mb,
    )


def _estimate_memory(model: Any) -> float:
    """Estimate model memory usage in MB."""
    total_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    return total_bytes / (1024 * 1024)
