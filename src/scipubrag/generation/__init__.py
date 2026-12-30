from __future__ import annotations

from typing import TYPE_CHECKING

from scipubrag.generation.base import LLM, FakeLLM, Generation, Message
from scipubrag.generation.ollama import OllamaLLM

if TYPE_CHECKING:
    from scipubrag.config import GenerationConfig

__all__ = ["LLM", "FakeLLM", "Generation", "Message", "OllamaLLM", "get_llm"]


def get_llm(cfg: GenerationConfig) -> LLM:
    if cfg.provider == "ollama":
        return OllamaLLM(cfg.model, cfg.host, cfg.num_ctx, cfg.num_predict, cfg.temperature,
                         cfg.seed, cfg.think, cfg.timeout)
    if cfg.provider == "fake":
        return FakeLLM()
    raise ValueError(f"Unknown LLM provider {cfg.provider!r} (expected 'ollama' or 'fake')")
