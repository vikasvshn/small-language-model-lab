"""Prompt template management for different model formats."""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A chat message with role and content."""

    role: str  # "system", "user", "assistant"
    content: str


class PromptTemplate:
    """Base class for prompt templates."""

    name: str = "base"

    def format(self, messages: list[Message]) -> str:
        """Format messages into a model-specific prompt string."""
        raise NotImplementedError


class ChatMLTemplate(PromptTemplate):
    """ChatML format used by TinyLlama, Qwen2, and others.

    Format:
        <|im_start|>system
        You are a helpful assistant.<|im_end|>
        <|im_start|>user
        Hello!<|im_end|>
        <|im_start|>assistant
    """

    name = "chatml"

    def format(self, messages: list[Message]) -> str:
        """Format messages in ChatML style."""
        parts = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg.role}\n{msg.content}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)


class AlpacaTemplate(PromptTemplate):
    """Alpaca-style instruction format.

    Format:
        ### Instruction:
        {system + user message}

        ### Response:
    """

    name = "alpaca"

    def format(self, messages: list[Message]) -> str:
        """Format messages in Alpaca style."""
        system = ""
        instruction = ""
        for msg in messages:
            if msg.role == "system":
                system = msg.content
            elif msg.role == "user":
                instruction = msg.content

        prompt = ""
        if system:
            prompt += f"{system}\n\n"
        prompt += f"### Instruction:\n{instruction}\n\n### Response:\n"
        return prompt


class Phi3Template(PromptTemplate):
    """Phi-3 instruction format.

    Format:
        <|system|>
        You are a helpful assistant.<|end|>
        <|user|>
        Hello!<|end|>
        <|assistant|>
    """

    name = "phi3"

    def format(self, messages: list[Message]) -> str:
        """Format messages in Phi-3 style."""
        parts = []
        for msg in messages:
            parts.append(f"<|{msg.role}|>\n{msg.content}<|end|>")
        parts.append("<|assistant|>\n")
        return "\n".join(parts)


TEMPLATES: dict[str, type[PromptTemplate]] = {
    "chatml": ChatMLTemplate,
    "alpaca": AlpacaTemplate,
    "phi3": Phi3Template,
}


def get_template(name: str) -> PromptTemplate:
    """Get a prompt template by name."""
    cls = TEMPLATES.get(name)
    if cls is None:
        raise ValueError(f"Unknown template: {name}. Options: {list(TEMPLATES.keys())}")
    return cls()
