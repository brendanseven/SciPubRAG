import pytest

from scipubrag.chunking import SectionChunker
from scipubrag.config import RetrievalConfig
from scipubrag.embedding import FakeEmbedder
from scipubrag.index import Index
from scipubrag.retrieval import get_retriever
from scipubrag.retrieval.base import Retriever
from scipubrag.retrieval.hybrid import HybridRetriever
from scipubrag.types import Chunk, Hit


def _chunk(cid: str, doc: str = "d") -> Chunk:
    return Chunk(cid, doc, cid, cid)


class _Fixed(Retriever):
    def __init__(self, name: str, ids: list[str], doc_of: dict[str, str] | None = None):
        self.name, self.ids, self.doc_of = name, ids, doc_of or {}

    def retrieve(self, query, k=10, where=None):
        return [Hit(_chunk(c, self.doc_of.get(c, "d")), 1.0, self.name, r, {self.name: r})
                for r, c in enumerate(self.ids[:k], start=1)]


def test_rrf_scores_ranks_and_provenance():
    a = _Fixed("dense", ["x", "y", "z"])
    b = _Fixed("bm25", ["y", "w"])
    hits = HybridRetriever([(a, 1.0), (b, 1.0)], rrf_k=60).retrieve("q", k=4)
    assert [h.chunk.chunk_id for h in hits] == ["y", "x", "w", "z"]
    assert hits[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert hits[0].ranks == {"dense": 2, "bm25": 1}
    assert hits[1].ranks == {"dense": 1}
    assert [h.rank for h in hits] == [1, 2, 3, 4]
    assert {h.source for h in hits} == {"hybrid"}


def test_rrf_weights_and_max_per_doc():
    a = _Fixed("dense", ["x", "y"])
    b = _Fixed("bm25", ["y", "x"])
    assert HybridRetriever([(a, 1.0), (b, 3.0)]).retrieve("q", 2)[0].chunk.chunk_id == "y"

    docs = {"x": "d1", "y": "d1", "z": "d2"}
    c = _Fixed("dense", ["x", "y", "z"], docs)
    hits = HybridRetriever([(c, 1.0)], max_per_doc=1).retrieve("q", 3)
    assert [h.chunk.chunk_id for h in hits] == ["x", "z"]


def test_get_retriever_on_index(tmp_path, docs):
    chunks = SectionChunker().chunk_all(docs)
    Index.build(chunks, FakeEmbedder(), tmp_path / "idx", verbose=False)
    index = Index.load(tmp_path / "idx")
    cfg = RetrievalConfig()

    hits = get_retriever(cfg, index).retrieve("rainfall emission scenarios", k=3)
    assert hits[0].chunk.doc_id == "climate2023" and hits[0].source == "hybrid"
    assert get_retriever(cfg, index, "bm25").retrieve("soil", 1)[0].ranks == {"bm25": 1}

    cfg.dense_weight = 0  # dropped retriever: only bm25 contributes
    hits = get_retriever(cfg, index).retrieve("soil nitrogen", k=5)
    assert all(set(h.ranks) == {"bm25"} for h in hits)

    with pytest.raises(ValueError):
        get_retriever(cfg, index, "nope")
