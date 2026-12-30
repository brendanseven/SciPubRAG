import json

import pytest

from scipubrag.chunking import SectionChunker
from scipubrag.cli import main
from scipubrag.config import GenerationConfig, RetrievalConfig
from scipubrag.embedding import FakeEmbedder
from scipubrag.generation import FakeLLM, get_llm
from scipubrag.generation.citations import check_citations, is_refusal, parse_citations
from scipubrag.generation.ollama import read_stream
from scipubrag.generation.prompts import REFUSAL, build_prompt
from scipubrag.index import Index
from scipubrag.rag import RAG
from scipubrag.retrieval import get_retriever
from scipubrag.types import Chunk, Hit


def _hit(i: int, words: int = 100) -> Hit:
    text = " ".join(["word"] * words)
    return Hit(Chunk(f"c{i}", "doc", text, text, first_author="Ada", year="2023"), 1.0, rank=i)


def test_parse_and_check_citations():
    text = "A [1]. B [2, 3][1]. C [9]. Not a cite: [x]."
    assert parse_citations(text) == [1, 2, 3, 9]
    valid, warnings = check_citations(text, 3)
    assert valid == [1, 2, 3] and "[9]" in warnings[0]
    assert check_citations("No cites here.", 3)[1] == ["Answer has no citations"]
    assert check_citations(REFUSAL, 3) == ([], [])
    assert is_refusal("  " + REFUSAL.upper().replace(" ", "\n "))


def test_prompt_numbers_sources_and_drops_what_doesnt_fit():
    hits = [_hit(i) for i in range(1, 6)]
    roomy = build_prompt("Q?", hits, num_ctx=8192, num_predict=1024)
    assert len(roomy.sources) == 5 and not roomy.dropped
    user = roomy.messages[1]["content"]
    assert user.index("[1] Ada 2023") < user.index("[5] Ada 2023") < user.index("Question: Q?")

    tight = build_prompt("Q?", hits, num_ctx=1024 + 600, num_predict=1024)
    assert 0 < len(tight.sources) < 5
    assert tight.sources + tight.dropped == hits  # rank order kept, nothing lost silently
    assert tight.est_tokens * 1.15 + 1024 <= 1024 + 600


def test_read_ollama_stream():
    lines = [json.dumps(x).encode() for x in [
        {"message": {"content": "", "thinking": "hmm"}},
        {"message": {"content": "Hello "}}, {"message": {"content": "[1]."}},
        {"message": {"content": ""}, "done": True, "done_reason": "length",
         "prompt_eval_count": 50, "eval_count": 3}]]
    pieces: list[str] = []
    gen = read_stream(lines, pieces.append)
    assert gen.text == "Hello [1]." and pieces == ["Hello ", "[1]."]
    assert gen.thinking == "hmm" and (gen.prompt_tokens, gen.completion_tokens) == (50, 3)
    assert gen.truncated
    with pytest.raises(RuntimeError):
        read_stream([b'{"error": "boom"}'], None)


@pytest.fixture
def index(tmp_path, docs):
    Index.build(SectionChunker().chunk_all(docs), FakeEmbedder(), tmp_path / "idx", verbose=False)
    return Index.load(tmp_path / "idx")


def test_rag_ask(index):
    retriever = get_retriever(RetrievalConfig(), index)
    rag = RAG(retriever, FakeLLM("Rainfall was projected [1] and [7]."), GenerationConfig(), k=3)
    streamed: list[str] = []
    answer = rag.ask("rainfall emission scenarios", on_token=streamed.append)
    assert "".join(streamed) == answer.text
    assert list(answer.sources) == [1] and answer.sources[1] is answer.hits[0]
    assert answer.hits[0].chunk.doc_id == "climate2023" and answer.n_in_prompt == 3
    assert not answer.refused and any("[7]" in w for w in answer.warnings)

    refused = RAG(retriever, FakeLLM(REFUSAL), GenerationConfig()).ask("who won the cup?")
    assert refused.refused and refused.sources == {} and refused.warnings == []


def test_get_llm():
    assert isinstance(get_llm(GenerationConfig(provider="fake")), FakeLLM)
    with pytest.raises(ValueError):
        get_llm(GenerationConfig(provider="nope"))


def test_cli_ask(tmp_path, docs, capsys):
    Index.build(SectionChunker().chunk_all(docs), FakeEmbedder(), tmp_path / "index" / "default",
                verbose=False)
    args = ["--set", f"paths.index_dir='{tmp_path / 'index'}'",
            "--set", "generation.provider='fake'"]
    assert main(args + ["ask", "soil nitrogen", "-k", "2", "--no-stream"]) == 0
    out = capsys.readouterr().out
    assert "fake answer [1]" in out and "Sources:\n  [1] Lovelace 2023" in out


def test_cli_chat_loops_until_eof(tmp_path, docs, capsys, monkeypatch):
    Index.build(SectionChunker().chunk_all(docs), FakeEmbedder(), tmp_path / "index" / "default",
                verbose=False)
    questions = iter(["soil nitrogen", "rainfall"])

    def fake_input(prompt=""):
        try:
            return next(questions)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    args = ["--set", f"paths.index_dir='{tmp_path / 'index'}'",
            "--set", "generation.provider='fake'"]
    assert main(args + ["chat"]) == 0
    assert capsys.readouterr().out.count("fake answer [1]") == 2
