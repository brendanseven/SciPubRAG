"""Retrieve, prompt, generate, check citations: one question in, one Answer out.

The Answer keeps everything the evaluation needs (all hits, what fit in the prompt, token
counts, timings, warnings), so step 3 can score retrieval and generation from one call.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from scipubrag.config import Config, GenerationConfig
from scipubrag.generation import LLM, get_llm
from scipubrag.generation.citations import check_citations, is_refusal
from scipubrag.generation.prompts import build_prompt
from scipubrag.index import Index
from scipubrag.retrieval import get_retriever
from scipubrag.retrieval.base import Retriever
from scipubrag.stores.base import Where
from scipubrag.types import Hit


@dataclass
class Answer:
    question: str
    text: str
    sources: dict[int, Hit]  # cited sources, keyed by their [n] in the prompt
    hits: list[Hit]  # everything retrieved, in rank order
    n_in_prompt: int  # hits[:n_in_prompt] were given to the LLM
    refused: bool
    thinking: str = ""
    est_prompt_tokens: int = 0  # our estimate, used for the budget
    prompt_tokens: int = 0  # the model's own count
    completion_tokens: int = 0
    timings: dict[str, float] = field(default_factory=dict)  # seconds
    warnings: list[str] = field(default_factory=list)


class RAG:
    def __init__(self, retriever: Retriever, llm: LLM, gen: GenerationConfig, k: int = 8):
        self.retriever = retriever
        self.llm = llm
        self.gen = gen
        self.k = k

    @classmethod
    def from_config(cls, cfg: Config) -> RAG:
        index = Index.load(cfg.index_path)
        return cls(get_retriever(cfg.retrieval, index), get_llm(cfg.generation),
                   cfg.generation, cfg.retrieval.k)

    def ask(self, question: str, where: Where | None = None, k: int | None = None,
            on_token: Callable[[str], None] | None = None) -> Answer:
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(question, k or self.k, where)
        t1 = time.perf_counter()
        prompt = build_prompt(question, hits, self.gen.num_ctx, self.gen.num_predict,
                              self.gen.budget_margin)
        gen = self.llm.generate(prompt.messages, on_token)
        t2 = time.perf_counter()

        valid, warnings = check_citations(gen.text, len(prompt.sources))
        if prompt.dropped:
            warnings.append(f"{len(prompt.dropped)} source(s) didn't fit in num_ctx and were "
                            f"left out: {[h.chunk.chunk_id for h in prompt.dropped]}")
        if gen.prompt_tokens > self.gen.num_ctx - self.gen.num_predict:
            warnings.append(f"Prompt used {gen.prompt_tokens} of num_ctx={self.gen.num_ctx} "
                            "tokens; raise budget_margin or num_ctx")
        if gen.truncated:
            warnings.append(f"Answer hit num_predict={self.gen.num_predict} and may be cut off")

        return Answer(
            question=question, text=gen.text,
            sources={n: prompt.sources[n - 1] for n in valid}, hits=hits,
            n_in_prompt=len(prompt.sources), refused=is_refusal(gen.text),
            thinking=gen.thinking, est_prompt_tokens=prompt.est_tokens,
            prompt_tokens=gen.prompt_tokens, completion_tokens=gen.completion_tokens,
            timings={"retrieval": t1 - t0, "generation": t2 - t1}, warnings=warnings)
