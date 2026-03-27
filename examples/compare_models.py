"""Example: Compare different small language models on the same prompt.

Usage:
    python -m examples.compare_models
"""

from src.config import MODEL_REGISTRY, ModelConfig
from src.inference import InferenceEngine
from src.model_loader import load_model
from src.prompt_templates import Message


def main() -> None:
    prompt = "Explain the difference between a compiler and an interpreter in 2 sentences."

    for key, info in MODEL_REGISTRY.items():
        print(f"\n{'='*60}")
        print(f"  Model: {info['name']} ({info['params']})")
        print(f"{'='*60}")

        try:
            config = ModelConfig(model_name=info["name"])
            loaded = load_model(config)
            engine = InferenceEngine(loaded, template_name=info["template"])

            result = engine.generate(
                messages=[
                    Message(role="system", content="You are a helpful assistant."),
                    Message(role="user", content=prompt),
                ],
                max_new_tokens=128,
                temperature=0.7,
            )

            print(f"  Response: {result.text}")
            print(f"  Tokens: {result.tokens_generated}, Speed: {result.tokens_per_second:.1f} tok/s")
            print(f"  Memory: {loaded.memory_mb:.0f} MB")
        except Exception as e:
            print(f"  Error: {e}")


if __name__ == "__main__":
    main()
