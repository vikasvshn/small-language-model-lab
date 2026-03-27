"""Inference engine for local language models."""

import logging
import time
from dataclasses import dataclass

import torch

from .config import ModelConfig, get_model_config
from .model_loader import LoadedModel, load_model
from .prompt_templates import Message, get_template

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Result from a single inference call."""

    text: str
    tokens_generated: int
    time_seconds: float
    tokens_per_second: float


class InferenceEngine:
    """Run inference on loaded language models."""

    def __init__(self, loaded_model: LoadedModel, template_name: str = "chatml") -> None:
        self.loaded = loaded_model
        self.model = loaded_model.model
        self.tokenizer = loaded_model.tokenizer
        self.template = get_template(template_name)

    def generate(
        self,
        messages: list[Message],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> InferenceResult:
        """Generate text from a list of chat messages."""
        prompt = self.template.format(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.model.device)
        input_length = input_ids.shape[1]

        start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else 1.0,
                top_p=top_p if do_sample else 1.0,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed = time.perf_counter() - start

        new_tokens = outputs[0][input_length:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        tokens_generated = len(new_tokens)
        tps = tokens_generated / elapsed if elapsed > 0 else 0

        return InferenceResult(
            text=text.strip(),
            tokens_generated=tokens_generated,
            time_seconds=elapsed,
            tokens_per_second=tps,
        )

    def chat(self, user_message: str, system_message: str = "You are a helpful assistant.") -> InferenceResult:
        """Convenience method for single-turn chat."""
        messages = [
            Message(role="system", content=system_message),
            Message(role="user", content=user_message),
        ]
        return self.generate(messages)


def main() -> None:
    """Demo: load a model and run inference."""
    config = get_model_config()
    loaded = load_model(config)

    template_name = "chatml"
    # Auto-detect template from model name
    model_lower = config.model_name.lower()
    if "phi-3" in model_lower or "phi3" in model_lower:
        template_name = "phi3"

    engine = InferenceEngine(loaded, template_name=template_name)

    prompts = [
        "What is machine learning in one sentence?",
        "Write a Python function to check if a number is prime.",
    ]

    for prompt in prompts:
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt}")
        print(f"{'='*60}")

        result = engine.chat(prompt)
        print(f"\nResponse: {result.text}")
        print(f"\nTokens: {result.tokens_generated}, Time: {result.time_seconds:.2f}s, Speed: {result.tokens_per_second:.1f} tok/s")

    print(f"\nModel: {loaded.model_name}")
    print(f"Memory: {loaded.memory_mb:.0f} MB")
    print(f"Device: {loaded.device}")


if __name__ == "__main__":
    main()
