"""Hybrid retrieval by weighted reciprocal rank fusion (RRF).

score(chunk) = sum over retrievers of weight / (rrf_k + rank). RRF uses ranks only, so it
needs no normalisation between cosine similarities and unbounded BM25 scores. The fused
score only orders hits within one query; it is not comparable to dense or BM25 scores.
"""

from __future__ import annotations

from scipubrag.retrieval.base import Retriever
from scipubrag.stores.base import Where
from scipubrag.types import Hit


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(self, retrievers: list[tuple[Retriever, float]], rrf_k: int = 60,
                 candidates: int = 30, max_per_doc: int = 0):
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever with weight > 0")
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.max_per_doc = max_per_doc  # 0 = no limit

    def retrieve(self, query: str, k: int = 10, where: Where | None = None) -> list[Hit]:
        fused: dict[str, Hit] = {}
        for retriever, weight in self.retrievers:
            for h in retriever.retrieve(query, max(self.candidates, k), where):
                f = fused.setdefault(h.chunk.chunk_id, Hit(h.chunk, 0.0, self.name))
                f.score += weight / (self.rrf_k + h.rank)
                f.ranks.update(h.ranks)
        ranked = sorted(fused.values(), key=lambda h: h.score, reverse=True)

        out: list[Hit] = []
        per_doc: dict[str, int] = {}
        for h in ranked:
            if self.max_per_doc and per_doc.get(h.chunk.doc_id, 0) >= self.max_per_doc:
                continue
            per_doc[h.chunk.doc_id] = per_doc.get(h.chunk.doc_id, 0) + 1
            h.rank = len(out) + 1
            out.append(h)
            if len(out) == k:
                break
        return out
