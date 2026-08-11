# Build Your RAG — Hands-On (2026 rebuild)

The LangChain *RAG from Scratch* notebooks, rebuilt to run with **no OpenAI key and no
Cohere key**, on local models by default. Companion to the *Build Your RAG* deck.

The original notebooks are kept unchanged in `../handson-rag/` for reference.

## Quickstart

```bash
cd handson-rag-2026
uv venv --python 3.12
uv pip install -r requirements.txt
cp .env.example .env          # then edit
ollama pull qwen3:8b
ollama pull nomic-embed-text
.venv/bin/python -m jupyter lab
```

First run of notebook 1 builds the vector index and writes it to `chroma_db/`. Every run
after that loads it from disk.

## Backends

Set `RAG_PROVIDER` in `.env`. Nothing else changes — every notebook imports `llm` and
`embeddings` from `rag_providers`, so the retrieval architecture is identical across all
three. Demonstrating that is itself a teaching point.

| Provider | Cost | Needs | Notes |
| --- | --- | --- | --- |
| `ollama` *(default)* | free | Ollama running | works offline, no rate limits, no key on screen |
| `gemini` | free tier | `GOOGLE_API_KEY` from [AI Studio](https://aistudio.google.com/apikey) | 1,500 req/day; free-tier prompts may be used for training |
| `vertex` | paid (small) | GCP project + `gcloud auth application-default login` | data not used for training; the enterprise comparison |

Switching backends re-indexes automatically: `chroma_db/` is namespaced per embedding
model, because different models produce different vector dimensions.

## The notebooks

| Notebook | Techniques | Deck section | Runtime |
| --- | --- | --- | --- |
| `rag_from_scratch_1_to_4` | indexing, embeddings, retrieval, generation | Stage 1-3 | ~20s |
| `rag_from_scratch_5_to_9` | Multi-Query, RAG-Fusion, decomposition, step-back, HyDE | Query Transformation | ~2m10s |
| `rag_from_scratch_10_and_11` | logical + semantic routing, query construction | Query Routing / Construction | ~40s |
| `rag_from_scratch_12_to_14` | multi-representation indexing (RAPTOR + ColBERT as reference) | Multi-Vector / ColBERT | ~1m30s |
| `rag_from_scratch_15_to_18` | cross-encoder reranking (CRAG + Self-RAG as reference) | Reranking / Self-RAG | ~20s |

Measured on an M4 Max with `qwen3:8b`, index already built. The slowest single cells are
step-back (~32s) and document summarisation (~81s) — worth a talking point rather than
silence while they run.

Re-warm everything before a session:

```bash
.venv/bin/python run_notebooks.py rag_from_scratch_*.ipynb
```

## What changed from the 2024 original

**Removing the paid dependencies**

- `ChatOpenAI` / `OpenAIEmbeddings` → `rag_providers.llm` / `.embeddings`
- `CohereRerank` → local `CrossEncoderReranker` with `BAAI/bge-reranker-base`, which has
  the bonus of exposing real relevance scores you can put on screen
- `hub.pull("rlm/rag-prompt")` → the prompt written out in `rag_common.RAG_PROMPT`; it
  needed a network call and a LangSmith key, and students could not read it

**Library migrations** (the originals do not import on current LangChain)

- `langchain_core.pydantic_v1` → Pydantic v2 directly (the shim was removed in core 1.x)
- `langchain.retrievers.*`, `langchain.storage`, `langchain.utils.math` → `langchain_classic.*`
- `langchain_community.vectorstores.Chroma` → `langchain-chroma`
- `langchain.text_splitter` → `langchain_text_splitters`
- `LANGCHAIN_*` environment variables → `LANGSMITH_*`

**Made safe to demo live**

- The index is persisted, so nothing re-embeds in front of an audience
- The YouTube metadata example is fixed rather than fetched — `pytube` breaks often
- RAPTOR and ColBERT are reference-only: both pull large models and take minutes
- Ollama's context window is set explicitly (see below)

## Is LangChain itself free?

Yes, and it needs no endpoint. Three different things share the name:

1. **The `langchain` packages** — MIT-licensed libraries that run entirely on your
   machine. No key, no account, no network. This is ~95% of what these notebooks use.
2. **LangSmith** (`LANGSMITH_API_KEY`) — a hosted tracing service. Entirely optional;
   set `LANGSMITH_TRACING=false` and everything still works. Free Developer tier is 1
   seat and 5,000 traces/month, far more than a class needs.
3. **LangChain Hub** (`hub.pull`) — the only piece that genuinely required a key at
   runtime, which is why the prompt is inlined here.

## Troubleshooting

**LangSmith returns 403 Forbidden.** The account is in the EU region and the SDK defaults
to the US endpoint. Set `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`. Run
`rag_providers.check_tracing()` to confirm before a session — the first cell of notebook 1
already does.

**The kernel dies during Multi-Query or RAG-Fusion.** `sentence-transformers`/torch
segfaults when driven from several threads, and those chains fan retrieval out in
parallel. This is why embeddings go through the Ollama server rather than running
in-process. If you switch embeddings back to `HuggingFaceEmbeddings`, expect crashes.
The cross-encoder in notebook 15-18 is fine because reranking is a single sequential call.

**Answers ignore the end of a long document.** Ollama defaults to a 4096-token context
window whatever the model supports, and truncates *silently*. `rag_providers.get_llm()`
sets it explicitly; pass `num_ctx=` for prompts that stuff in a lot of context.

**Structured output produces a wrong filter.** Expected, and deliberately left visible in
notebook 10-11 — `qwen3:8b` inverts "published before 2024" into an `earliest_publish_date`.
Switch to `RAG_PROVIDER=gemini` to compare. Schema validity is not correctness.

**Model is slow on the first call of a session.** Ollama unloads after idling. Run one
throwaway question a few minutes before starting to keep the weights resident.

## Security

`.env` is gitignored and holds the LangSmith key, so no credential appears in a notebook
cell you might scroll past on a projector. Rotate keys at
[smith.langchain.com/settings](https://smith.langchain.com/settings) if one is ever shared.
