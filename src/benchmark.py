"""Benchmark suite — compare models across quantization levels."""

import json
import logging
import os
import sys
from dataclasses import dataclass, field

from tabulate import tabulate

from .config import MODEL_REGISTRY, ModelConfig, QuantizationConfig
from .inference import InferenceEngine
from .model_loader import LoadedModel, load_model
from .prompt_templates import Message

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BENCHMARK_PROMPTS = [
    "Explain what a neural network is in 2-3 sentences.",
    "Write a Python function that reverses a string.",
    "What are the three laws of thermodynamics?",
    "Summarize the concept of supply and demand in economics.",
    "What is the difference between TCP and UDP?",
]


@dataclass
class BenchmarkResult:
    """Results from benchmarking a single model configuration."""

    model_name: str
    quantization: str
    memory_mb: float
    load_time_s: float
    avg_tokens_per_second: float
    avg_tokens_generated: float
    total_time_s: float
    responses: list[dict[str, str]] = field(default_factory=list)


def benchmark_model(
    model_config: ModelConfig,
    quant_config: QuantizationConfig,
    prompts: list[str],
    template_name: str = "chatml",
) -> BenchmarkResult:
    """Benchmark a single model configuration."""
    loaded = load_model(model_config, quant_config)

    engine = InferenceEngine(loaded, template_name=template_name)

    total_tps = 0.0
    total_tokens = 0
    total_time = 0.0
    responses = []

    for prompt in prompts:
        result = engine.generate(
            messages=[
                Message(role="system", content="You are a helpful assistant."),
                Message(role="user", content=prompt),
            ],
            max_new_tokens=128,
            temperature=0.7,
        )

        total_tps += result.tokens_per_second
        total_tokens += result.tokens_generated
        total_time += result.time_seconds
        responses.append({
            "prompt": prompt,
            "response": result.text[:200],
            "tokens": str(result.tokens_generated),
            "tps": f"{result.tokens_per_second:.1f}",
        })

    n = len(prompts)
    return BenchmarkResult(
        model_name=model_config.model_name,
        quantization=quant_config.method,
        memory_mb=loaded.memory_mb,
        load_time_s=loaded.load_time_seconds,
        avg_tokens_per_second=total_tps / n,
        avg_tokens_generated=total_tokens / n,
        total_time_s=total_time,
        responses=responses,
    )


def run_benchmarks(model_keys: list[str] | None = None) -> list[BenchmarkResult]:
    """Run benchmarks across selected models and quantization configs."""
    if model_keys is None:
        model_keys = list(MODEL_REGISTRY.keys())

    quant_configs = [
        QuantizationConfig(method="none"),
        QuantizationConfig(method="int8"),
        QuantizationConfig(method="int4"),
    ]

    results = []
    for key in model_keys:
        model_info = MODEL_REGISTRY.get(key)
        if not model_info:
            logger.warning("Unknown model key: %s", key)
            continue

        for qconfig in quant_configs:
            logger.info("Benchmarking %s (%s)...", key, qconfig.method)
            config = ModelConfig(model_name=model_info["name"])

            try:
                result = benchmark_model(
                    config, qconfig, BENCHMARK_PROMPTS,
                    template_name=model_info["template"],
                )
                results.append(result)
            except Exception:
                logger.exception("Failed to benchmark %s (%s)", key, qconfig.method)

    return results


def print_results(results: list[BenchmarkResult]) -> None:
    """Print benchmark results as a formatted table."""
    table = []
    for r in results:
        name = r.model_name.split("/")[-1]
        table.append([
            name,
            r.quantization,
            f"{r.memory_mb:.0f}",
            f"{r.load_time_s:.1f}",
            f"{r.avg_tokens_per_second:.1f}",
            f"{r.avg_tokens_generated:.0f}",
        ])

    headers = ["Model", "Quant", "Memory (MB)", "Load (s)", "Tok/s", "Avg Tokens"]
    print("\n" + tabulate(table, headers=headers, tablefmt="grid"))


def main() -> None:
    """Run full benchmark suite."""
    model_keys = sys.argv[1:] if len(sys.argv) > 1 else None
    results = run_benchmarks(model_keys)
    print_results(results)

    os.makedirs("benchmark_results", exist_ok=True)
    output = [
        {
            "model": r.model_name,
            "quantization": r.quantization,
            "memory_mb": r.memory_mb,
            "load_time_s": r.load_time_s,
            "avg_tps": r.avg_tokens_per_second,
            "responses": r.responses,
        }
        for r in results
    ]
    with open("benchmark_results/results.json", "w") as f:
        json.dump(output, f, indent=2)


if __name__ == "__main__":
    main()
