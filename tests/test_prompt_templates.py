"""Tests for prompt template formatting."""

import pytest

from src.prompt_templates import (
    AlpacaTemplate,
    ChatMLTemplate,
    Message,
    Phi3Template,
    get_template,
)


@pytest.fixture
def messages() -> list[Message]:
    """Sample chat messages."""
    return [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="user", content="Hello!"),
    ]


class TestChatMLTemplate:
    """Tests for ChatML formatting."""

    def test_basic_format(self, messages: list[Message]) -> None:
        template = ChatMLTemplate()
        result = template.format(messages)
        assert "<|im_start|>system" in result
        assert "<|im_start|>user" in result
        assert "<|im_start|>assistant" in result
        assert "You are a helpful assistant." in result
        assert "Hello!" in result

    def test_ends_with_assistant(self, messages: list[Message]) -> None:
        template = ChatMLTemplate()
        result = template.format(messages)
        assert result.strip().endswith("<|im_start|>assistant")


class TestAlpacaTemplate:
    """Tests for Alpaca formatting."""

    def test_basic_format(self, messages: list[Message]) -> None:
        template = AlpacaTemplate()
        result = template.format(messages)
        assert "### Instruction:" in result
        assert "### Response:" in result
        assert "Hello!" in result

    def test_includes_system(self, messages: list[Message]) -> None:
        template = AlpacaTemplate()
        result = template.format(messages)
        assert "You are a helpful assistant." in result


class TestPhi3Template:
    """Tests for Phi-3 formatting."""

    def test_basic_format(self, messages: list[Message]) -> None:
        template = Phi3Template()
        result = template.format(messages)
        assert "<|system|>" in result
        assert "<|user|>" in result
        assert "<|assistant|>" in result
        assert "<|end|>" in result


class TestGetTemplate:
    """Tests for the template factory."""

    def test_chatml(self) -> None:
        t = get_template("chatml")
        assert isinstance(t, ChatMLTemplate)

    def test_alpaca(self) -> None:
        t = get_template("alpaca")
        assert isinstance(t, AlpacaTemplate)

    def test_phi3(self) -> None:
        t = get_template("phi3")
        assert isinstance(t, Phi3Template)

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown template"):
            get_template("unknown")
