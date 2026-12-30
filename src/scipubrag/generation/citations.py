"""Find [n] / [n, m] citations in an answer and check them against the sources given."""

from __future__ import annotations

import re

from scipubrag.generation.prompts import REFUSAL

# shortcut: ranges like [1-3] are not parsed (counted as no citation); add if models use them
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def parse_citations(text: str) -> list[int]:
    """Cited source numbers, in order of first appearance."""
    seen: dict[int, None] = {}
    for group in _CITE.findall(text):
        for n in group.split(","):
            seen[int(n)] = None
    return list(seen)


def is_refusal(text: str) -> bool:
    norm = " ".join(text.split()).lower()
    return REFUSAL.lower() in norm


def check_citations(text: str, n_sources: int) -> tuple[list[int], list[str]]:
    """Return (valid cited numbers, warnings)."""
    cited = parse_citations(text)
    valid = [n for n in cited if 1 <= n <= n_sources]
    warnings = []
    if invalid := [n for n in cited if n not in valid]:
        warnings.append(f"Answer cites sources that weren't given: {invalid}")
    if not cited and not is_refusal(text):
        warnings.append("Answer has no citations")
    return valid, warnings
