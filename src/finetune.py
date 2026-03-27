"""Fine-tuning pipeline using LoRA/QLoRA on custom datasets."""

import json
import logging
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)

from .config import FineTuneConfig, ModelConfig, get_model_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Sample fine-tuning dataset (instruction-following)
SAMPLE_DATASET = [
    {
        "instruction": "What is the capital of France?",
        "response": "The capital of France is Paris.",
    },
    {
        "instruction": "Explain photosynthesis briefly.",
        "response": "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose and oxygen.",
    },
    {
        "instruction": "What is the Pythagorean theorem?",
        "response": "The Pythagorean theorem states that in a right triangle, the square of the hypotenuse equals the sum of squares of the other two sides: a² + b² = c².",
    },
    {
        "instruction": "Define machine learning.",
        "response": "Machine learning is a subset of AI where systems learn patterns from data to make predictions or decisions without being explicitly programmed.",
    },
    {
        "instruction": "What is the speed of light?",
        "response": "The speed of light in a vacuum is approximately 299,792,458 meters per second, or about 186,282 miles per second.",
    },
    {
        "instruction": "Explain what an API is.",
        "response": "An API (Application Programming Interface) is a set of rules and protocols that allows different software applications to communicate with each other.",
    },
    {
        "instruction": "What is DNA?",
        "response": "DNA (deoxyribonucleic acid) is a molecule that carries genetic instructions for the development, functioning, growth, and reproduction of all living organisms.",
    },
    {
        "instruction": "What causes rain?",
        "response": "Rain occurs when water vapor in the atmosphere condenses into droplets that become too heavy to remain suspended in clouds, falling to the ground as precipitation.",
    },
]


def format_for_training(
    examples: list[dict[str, str]],
    tokenizer: AutoTokenizer,
    max_length: int = 512,
) -> Dataset:
    """Format instruction-response pairs for training."""

    def format_example(example: dict[str, str]) -> str:
        return (
            f"<|im_start|>user\n{example['instruction']}<|im_end|>\n"
            f"<|im_start|>assistant\n{example['response']}<|im_end|>"
        )

    formatted = [format_example(ex) for ex in examples]

    encodings = tokenizer(
        formatted,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )

    return Dataset.from_dict({
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "labels": encodings["input_ids"].clone(),
    })


def setup_lora(
    model: AutoModelForCausalLM,
    ft_config: FineTuneConfig,
    is_quantized: bool = False,
) -> AutoModelForCausalLM:
    """Apply LoRA configuration to a model."""
    if is_quantized:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=ft_config.lora_r,
        lora_alpha=ft_config.lora_alpha,
        lora_dropout=ft_config.lora_dropout,
        target_modules=ft_config.target_modules,
    )

    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "LoRA applied: %d trainable / %d total params (%.2f%%)",
        trainable, total, 100.0 * trainable / total,
    )

    return model


def run_finetuning(
    model_config: ModelConfig | None = None,
    ft_config: FineTuneConfig | None = None,
    use_qlora: bool = False,
    dataset: list[dict[str, str]] | None = None,
) -> str:
    """Run the fine-tuning pipeline.

    Returns:
        Path to the saved LoRA adapter.
    """
    model_config = model_config or get_model_config()
    ft_config = ft_config or FineTuneConfig()
    dataset = dataset or SAMPLE_DATASET

    logger.info("Starting fine-tuning: %s (QLoRA=%s)", model_config.model_name, use_qlora)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name,
        cache_dir=model_config.cache_dir,
        token=model_config.hf_token,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model (with optional quantization for QLoRA)
    model_kwargs = {
        "cache_dir": model_config.cache_dir,
        "token": model_config.hf_token,
        "trust_remote_code": True,
    }

    if use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float16
        if torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_config.model_name, **model_kwargs)

    # Apply LoRA
    model = setup_lora(model, ft_config, is_quantized=use_qlora)

    # Prepare dataset
    train_dataset = format_for_training(dataset, tokenizer, ft_config.max_seq_length)
    logger.info("Training dataset: %d examples", len(train_dataset))

    # Training arguments
    training_args = TrainingArguments(
        output_dir=ft_config.output_dir,
        num_train_epochs=ft_config.num_epochs,
        per_device_train_batch_size=ft_config.batch_size,
        gradient_accumulation_steps=ft_config.gradient_accumulation_steps,
        learning_rate=ft_config.learning_rate,
        logging_steps=1,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
    )

    # Train
    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )

    trainer.train()

    # Save adapter
    adapter_path = os.path.join(ft_config.output_dir, "final_adapter")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    logger.info("LoRA adapter saved to %s", adapter_path)

    return adapter_path


def main() -> None:
    """Run fine-tuning demo."""
    adapter_path = run_finetuning()
    print(f"\nFine-tuning complete. Adapter saved to: {adapter_path}")


if __name__ == "__main__":
    main()
