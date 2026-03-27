"""Example: Compare quantization levels (FP16, INT8, INT4) for a single model.

Usage:
    python -m examples.quantization_comparison
"""

from src.config import ModelConfig, QuantizationConfig
from src.inference import InferenceEngine
from src.model_loader import load_model
from src.prompt_templates import Message


def main() -> None:
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    prompt = "What is the difference between RAM and ROM?"

    configs = [
        ("FP16 (no quantization)", QuantizationConfig(method="none")),
        ("INT8", QuantizationConfig(method="int8")),
        ("INT4 (NF4)", QuantizationConfig(method="int4")),
    ]

    for label, qconfig in configs:
        print(f"\n{'='*60}")
        print(f"  {label}")
        print(f"{'='*60}")

        try:
            model_config = ModelConfig(model_name=model_name)
            loaded = load_model(model_config, qconfig)
            engine = InferenceEngine(loaded, template_name="chatml")

            result = engine.generate(
                messages=[
                    Message(role="system", content="You are a helpful assistant."),
                    Message(role="user", content=prompt),
                ],
                max_new_tokens=100,
            )

            print(f"  Response: {result.text[:200]}")
            print(f"  Memory: {loaded.memory_mb:.0f} MB")
            print(f"  Speed: {result.tokens_per_second:.1f} tok/s")
            print(f"  Load time: {loaded.load_time_seconds:.1f}s")
        except Exception as e:
            print(f"  Error: {e}")


if __name__ == "__main__":
    main()
