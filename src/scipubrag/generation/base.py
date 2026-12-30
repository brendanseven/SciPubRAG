"""LLM interface: chat messages in, a Generation out.

Streaming is a callback rather than a separate iterator method: one code path returns the
text and the token counts whether or not the caller wants tokens as they arrive.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": ...}


@dataclass
class Generation:
    text: str
    thinking: str = ""
    prompt_tokens: int = 0  # as counted by the model's own tokenizer (0 if unknown)
    completion_tokens: int = 0
    truncated: bool = False  # stopped at num_predict, so the answer may be cut off


class LLM(ABC):
    @abstractmethod
    def generate(self, messages: list[Message],
                 on_token: Callable[[str], None] | None = None) -> Generation:
        """Answer the conversation; call on_token with each piece of text as it streams."""

    @abstractmethod
    def info(self) -> dict:
        """Settings that affect the output (recorded with eval results)."""


class FakeLLM(LLM):
    """Returns a fixed reply, streamed word by word. For offline tests."""

    def __init__(self, reply: str = "This is a fake answer [1]."):
        self.reply = reply

    def generate(self, messages: list[Message],
                 on_token: Callable[[str], None] | None = None) -> Generation:
        if on_token:
            for i, word in enumerate(self.reply.split(" ")):
                on_token(word if i == 0 else " " + word)
        prompt = " ".join(m["content"] for m in messages)
        return Generation(self.reply, prompt_tokens=len(prompt.split()),
                          completion_tokens=len(self.reply.split()))

    def info(self) -> dict:
        return {"provider": "fake"}
