# SciPubRAG

As someone who previously worked in academic research, I have my hands on a lot of science papers.

Thus, I had an idea: A modular, evaluation-driven RAG (retrieval-augmented generation) pipeline for scientific
publications, running fully locally with [GROBID](https://github.com/kermitt2/grobid) for PDF
parsing and [Ollama](https://ollama.com) for embeddings and generation.

The pipeline can be reused for other corpora by swapping the loader.

**Status (WIP):** Ingestion, hybrid retrieval and cited answers (`scipubrag ask`) complete. Next: the evaluation harness.

## Architecture

```
            ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌─────────────┐
 PDFs ────▶ │  Loader  │──▶│ Chunker  │──▶│ Embedder │──▶│  Vector  │──▶│   Index     │
 (.md)      │ GROBID / │   │ section /│   │  Ollama /│   │  Store   │   │ + BM25      │
            │ Markdown │   │  fixed   │   │  fake    │   │ NumPy /  │   │ + manifest  │
            └──────────┘   └──────────┘   └──────────┘   │ Chroma   │   └─────────────┘
                 │              │                         └──────────┘
            data/parsed/   data/chunks/                                  index/<name>/
```

| Stage | Interface | Implementations |
|---|---|---|
| Loading | `Loader` | `GrobidLoader` (PDF via GROBID, TEI cached), `MarkdownLoader` |
| Chunking | `Chunker` | `SectionChunker` (structure-aware), `FixedSizeChunker` (baseline) |
| Embedding | `Embedder` | `OllamaEmbedder` (task prefixes handled), `FakeEmbedder` (tests) |
| Vector store | `VectorStore` | `NumpyStore` (exact search, default), `ChromaStore` (optional) |
| Keyword search | | `BM25Index` |
| Retrieval | `Retriever` | `DenseRetriever`, `BM25Retriever`, `HybridRetriever` (reciprocal rank fusion) |
| Generation | `LLM` | `OllamaLLM` (streamed `/api/chat`), `FakeLLM` (tests) |

Each stage writes its output to disk, so it can be inspected and later stages re-run on
their own.

## Quickstart

```bash
# 1. Services
docker compose up -d grobid          # GROBID on :8070
ollama pull nomic-embed-text         # Ollama installed natively (recommended on macOS)

# 2. Install
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"              # add ,chroma to use the Chroma backend (Python <= 3.14)

# 3. Ingest: put PDFs in data/pdfs/, then
scipubrag ingest

# 4. Smoke-test retrieval
scipubrag search "What dataset did they use?"

# 5. Ask questions (needs a chat model: ollama pull qwen3:8b)
scipubrag ask "What dataset did they use?"
scipubrag chat
```

## Configuration

Settings live in [`config/default.toml`](config/default.toml). Experiments are just other
config files or command-line overrides, and each gets its own index folder:

```bash
scipubrag --set chunking.target=250 --set chunking.max=350 --set index.name=c250 ingest
scipubrag --set chunking.strategy=fixed --set index.name=fixed512 ingest
scipubrag --set store.backend=chroma --set index.name=chroma ingest
```

Each index's `manifest.json` records the embedder, prefixes, chunking settings and a
fingerprint of the chunks, so an unchanged index is never re-embedded and results are traceable.

## Commands

| Command | Does |
|---|---|
| `scipubrag extract` | PDFs to TEI XML through GROBID (cached in `data/tei/`) |
| `scipubrag parse` | Sources to `data/parsed/<doc_id>.json` |
| `scipubrag chunk` | Parsed docs to `data/chunks/chunks.jsonl` |
| `scipubrag index` | Embed and store in `index/<name>/` |
| `scipubrag ingest` | All of the above |
| `scipubrag search "..."` | Dense and BM25 results side by side; `--mode dense\|bm25\|hybrid` for one list |
| `scipubrag ask "..."` | Answer with `[n]` citations and a Sources list; `--no-stream`, `--doc ID`, `-k N` |
| `scipubrag chat` | Ask in a loop; each question is answered on its own (no history) |
| `scipubrag info` / `config` | Show index manifest / effective config |

## Using it as a library

```python
from scipubrag.config import load_config
from scipubrag.index import Index

index = Index.load(load_config("config/default.toml").index_path)
for hit in index.dense_search("How was nitrogen measured?", k=5, where={"part": "body"}):
    print(hit.score, hit.chunk.citation())

# Hybrid retrieval as configured in [retrieval]; hit.ranks shows which retrievers found it
from scipubrag.retrieval import get_retriever

cfg = load_config("config/default.toml")
for hit in get_retriever(cfg.retrieval, index).retrieve("How was nitrogen measured?", k=5):
    print(hit.ranks, hit.chunk.citation())

# Full RAG: retrieve, prompt, generate, check citations
from scipubrag.rag import RAG

answer = RAG.from_config(cfg).ask("How was nitrogen measured?")
print(answer.text, answer.sources, answer.warnings)
```

To add a new kind of source, subclass `scipubrag.loaders.Loader` and implement `load(path)`.

## Design decisions

- **Structure-aware chunking:** Chunks follow paragraph and section boundaries from GROBID's TEI
  and carry a `Title > Section > Subsection` header in the embedded text. A fixed-size chunker is
  included as the baseline to compare against.
- **Exact search by default:** At this corpus size (hundreds to thousands of chunks) brute-force
  cosine search in NumPy is about as fast as an ANN index, loses no recall, and has no heavy
  dependencies. Chroma is available behind the same interface.
- **Hybrid retrieval by reciprocal rank fusion:** Dense search finds paraphrases; BM25 finds
  exact terms (gene names, "PM2.5", acronyms) that embeddings blur. RRF (`sum weight / (60 + rank)`)
  fuses the two by rank, so cosine and BM25 scores never need normalising. Each hit records the
  rank every retriever gave it, so the evaluation can show what each one contributes.
- **Grounded answers that can be checked:** Sources are numbered in the prompt and the model must
  cite them as `[n]`; citations are parsed afterwards and invalid or missing ones become warnings.
  Unanswerable questions get one fixed refusal sentence, so refusals can be counted exactly.
- **The prompt never overflows silently:** `num_ctx` is sent explicitly (Ollama otherwise truncates
  without an error), sources are added whole until the estimated size plus a 15% margin and the
  answer budget would exceed it, and any source left out is reported.
- **Repeatable generation:** `temperature = 0` and a fixed seed, so evaluation runs can be compared.
- **One filter language:** `where` filters (`$eq $ne $in $nin $gt $gte $lt $lte`) work the
  same across backends and BM25.
- **Few dependencies:** The core needs only `numpy` and `rank_bm25`; HTTP clients for GROBID and
  Ollama use the standard library.

## Development

```bash
pytest          # runs offline: uses the fake embedder and a fixture TEI file
ruff check .
```

## Known limitations

- GROBID extracts table contents poorly
- Scanned PDFs need OCR before GROBID can read them.

## License

MIT
