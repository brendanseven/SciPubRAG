"""Retrievers turn a question into ranked Hits.

Dense and BM25 retrievers are thin wrappers over `Index` searches; they exist so that the
RAG pipeline and the hybrid fuser depend on one interface, not on the Index's methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from scipubrag.index import Index
from scipubrag.stores.base import Where
from scipubrag.types import Hit


class Retriever(ABC):
    name: str = ""

    @abstractmethod
    def retrieve(self, query: str, k: int = 10, where: Where | None = None) -> list[Hit]:
        """Return up to k hits, best first, with `rank` starting at 1."""


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, index: Index):
        self.index = index

    def retrieve(self, query: str, k: int = 10, where: Where | None = None) -> list[Hit]:
        return self.index.dense_search(query, k, where)


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, index: Index):
        self.index = index

    def retrieve(self, query: str, k: int = 10, where: Where | None = None) -> list[Hit]:
        return self.index.keyword_search(query, k, where)
