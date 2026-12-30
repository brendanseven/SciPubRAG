"""Ollama chat over HTTP (standard library only), always streamed.

num_ctx is sent explicitly: Ollama's default window is small and it silently truncates
prompts that don't fit, which would drop retrieved sources without any error.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable

from scipubrag.generation.base import LLM, Generation, Message


def read_stream(lines: Iterable[bytes], on_token: Callable[[str], None] | None) -> Generation:
    """Collect Ollama's NDJSON chat stream into a Generation."""
    text: list[str] = []
    thinking: list[str] = []
    gen = Generation("")
    for line in lines:
        if not line.strip():
            continue
        part = json.loads(line)
        if "error" in part:
            raise RuntimeError(f"Ollama error: {part['error']}")
        msg = part.get("message", {})
        thinking.append(msg.get("thinking", ""))
        if piece := msg.get("content", ""):
            text.append(piece)
            if on_token:
                on_token(piece)
        if part.get("done"):
            gen.prompt_tokens = part.get("prompt_eval_count", 0)
            gen.completion_tokens = part.get("eval_count", 0)
            gen.truncated = part.get("done_reason") == "length"
    gen.text = "".join(text).strip()
    gen.thinking = "".join(thinking).strip()
    return gen


class OllamaLLM(LLM):
    def __init__(self, model: str = "qwen3:8b", host: str = "http://localhost:11434",
                 num_ctx: int = 8192, num_predict: int = 1024, temperature: float = 0.0,
                 seed: int = 42, think: bool = False, timeout: int = 300):
        self.model = model
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.temperature = temperature
        self.seed = seed
        self.think = think
        self.timeout = timeout

    def generate(self, messages: list[Message],
                 on_token: Callable[[str], None] | None = None) -> Generation:
        payload = {"model": self.model, "messages": messages, "stream": True,
                   "think": self.think,
                   "options": {"num_ctx": self.num_ctx, "num_predict": self.num_predict,
                               "temperature": self.temperature, "seed": self.seed}}
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return read_stream(resp, on_token)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise RuntimeError(
                    f"Model '{self.model}' isn't pulled. Run: ollama pull {self.model}") from e
            raise RuntimeError(f"Ollama error {e.code}: {e.read().decode()[:300]}") from e
        except (urllib.error.URLError, OSError) as e:
            raise ConnectionError(f"Can't reach Ollama at {self.host}. Is it running?") from e

    def info(self) -> dict:
        return {"provider": "ollama", "model": self.model, "num_ctx": self.num_ctx,
                "num_predict": self.num_predict, "temperature": self.temperature,
                "seed": self.seed, "think": self.think}
