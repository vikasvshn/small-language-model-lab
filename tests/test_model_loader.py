"""Tests for model loader utilities."""

import pytest
import torch

from src.model_loader import get_device, get_quantization_config
from src.config import QuantizationConfig


class TestGetDevice:
    """Tests for device resolution."""

    def test_cpu(self) -> None:
        assert get_device("cpu") == "cpu"

    def test_auto_resolves(self) -> None:
        device = get_device("auto")
        assert device in ("cpu", "cuda", "mps")


class TestGetQuantizationConfig:
    """Tests for quantization config creation."""

    def test_none_returns_none(self) -> None:
        config = QuantizationConfig(method="none")
        assert get_quantization_config(config) is None

    def test_int8_returns_config(self) -> None:
        config = QuantizationConfig(method="int8")
        bnb = get_quantization_config(config)
        assert bnb is not None

    def test_int4_returns_config(self) -> None:
        config = QuantizationConfig(method="int4")
        bnb = get_quantization_config(config)
        assert bnb is not None

    def test_invalid_method_raises(self) -> None:
        config = QuantizationConfig(method="invalid")
        with pytest.raises(ValueError, match="Unknown quantization"):
            get_quantization_config(config)
