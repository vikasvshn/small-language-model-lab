"""Tests for configuration."""

from src.config import (
    MODEL_REGISTRY,
    FineTuneConfig,
    ModelConfig,
    QuantizationConfig,
    get_model_config,
)


class TestModelConfig:
    """Tests for model configuration."""

    def test_defaults(self) -> None:
        config = ModelConfig()
        assert config.max_new_tokens == 256
        assert config.temperature == 0.7

    def test_custom_values(self) -> None:
        config = ModelConfig(model_name="test-model", max_new_tokens=100)
        assert config.model_name == "test-model"
        assert config.max_new_tokens == 100


class TestQuantizationConfig:
    """Tests for quantization configuration."""

    def test_default_none(self) -> None:
        config = QuantizationConfig()
        assert config.method == "none"

    def test_int4(self) -> None:
        config = QuantizationConfig(method="int4")
        assert config.method == "int4"
        assert config.use_double_quant is True


class TestFineTuneConfig:
    """Tests for fine-tuning configuration."""

    def test_defaults(self) -> None:
        config = FineTuneConfig()
        assert config.lora_r == 16
        assert config.lora_alpha == 32
        assert "q_proj" in config.target_modules


class TestModelRegistry:
    """Tests for the model registry."""

    def test_tinyllama_exists(self) -> None:
        assert "tinyllama" in MODEL_REGISTRY

    def test_registry_has_required_fields(self) -> None:
        for key, info in MODEL_REGISTRY.items():
            assert "name" in info
            assert "template" in info
            assert "params" in info
