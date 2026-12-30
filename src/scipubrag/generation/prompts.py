"""Prompt construction with a token budget.

Rules go in the system message. The user message lists numbered sources and then the
question, so the question sits closest to where the model starts writing. Sources are added
whole, best first, until the next one would overflow num_ctx; our token counts are only
estimates of the model's tokenizer, hence the safety margin.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from scipubrag.chunking.text import count_tokens
from scipubrag.generation.base import Message
from scipubrag.types import Hit

REFUSAL = "The provided sources do not contain enough information to answer this."

SYSTEM = f"""You answer questions about scientific papers using only the numbered sources given.

Rules:
- Use only information stated in the sources. Do not add outside knowledge.
- Cite the source of every claim with its number in square brackets, e.g. [1] or [2, 3].
- Cite only source numbers that are listed.
- If the sources do not contain the answer, reply with exactly this sentence and nothing else:
{REFUSAL}
- Be concise and precise."""


@dataclass
class Prompt:
    messages: list[Message]
    sources: list[Hit]  # in prompt order: sources[0] is [1]
    dropped: list[Hit] = field(default_factory=list)  # didn't fit the budget
    est_tokens: int = 0


def format_source(n: int, hit: Hit) -> str:
    return f"[{n}] {hit.chunk.citation()}\n{hit.chunk.text}"


def _user_message(question: str, blocks: list[str]) -> str:
    sources = "\n\n".join(blocks) if blocks else "(no sources found)"
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def build_prompt(question: str, hits: list[Hit], num_ctx: int, num_predict: int,
                 margin: float = 0.15) -> Prompt:
    def fits(blocks: list[str]) -> bool:
        est = count_tokens(SYSTEM) + count_tokens(_user_message(question, blocks))
        return est * (1 + margin) + num_predict <= num_ctx

    blocks: list[str] = []
    used: list[Hit] = []
    for i, hit in enumerate(hits):
        block = format_source(len(blocks) + 1, hit)
        if not fits([*blocks, block]):
            dropped = hits[i:]  # keep rank order: stop at the first source that doesn't fit
            break
        blocks.append(block)
        used.append(hit)
    else:
        dropped = []

    user = _user_message(question, blocks)
    return Prompt([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                  used, dropped, count_tokens(SYSTEM) + count_tokens(user))
