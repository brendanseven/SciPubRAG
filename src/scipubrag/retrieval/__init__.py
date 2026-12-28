from __future__ import annotations

from typing import TYPE_CHECKING

from scipubrag.retrieval.bm25 import BM25Index, tokenize

if TYPE_CHECKING:
    from scipubrag.config import RetrievalConfig
    from scipubrag.index import Index
    from scipubrag.retrieval.base import Retriever

__all__ = ["BM25Index", "get_retriever", "tokenize"]

MODES = ("dense", "bm25", "hybrid")


def get_retriever(cfg: RetrievalConfig, index: Index, mode: str | None = None) -> Retriever:
    """Build the retriever for `mode` (default: cfg.mode)."""
    # Imported here: index.py imports retrieval.bm25, so a top-level import would be circular.
    from scipubrag.retrieval.base import BM25Retriever, DenseRetriever
    from scipubrag.retrieval.hybrid import HybridRetriever

    mode = mode or cfg.mode
    if mode == "dense":
        return DenseRetriever(index)
    if mode == "bm25":
        return BM25Retriever(index)
    if mode == "hybrid":
        parts = [(DenseRetriever(index), cfg.dense_weight), (BM25Retriever(index), cfg.bm25_weight)]
        return HybridRetriever([(r, w) for r, w in parts if w > 0], cfg.rrf_k, cfg.candidates,
                               cfg.max_per_doc)
    raise ValueError(f"Unknown retrieval mode {mode!r} (expected one of {', '.join(MODES)})")
