"""Shared corpus, index and prompt helpers for the hands-on notebooks.

Two things here exist specifically to make the notebooks safe to run live:

1. The Chroma index is persisted to disk, so a demo never has to re-scrape the
   blog and re-embed it in front of an audience.
2. The RAG prompt is written out in full rather than fetched from LangChain Hub
   with `hub.pull("rlm/rag-prompt")`, which needs a network call and a LangSmith
   key. Students can also read the prompt, which is the more useful outcome.
"""

from __future__ import annotations

import re
from pathlib import Path

import bs4
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

import rag_providers

HERE = Path(__file__).parent

# Lilian Weng's agents post: the corpus the original course uses throughout.
BLOG_URL = "https://lilianweng.github.io/posts/2023-06-23-agent/"

# The text of hub.pull("rlm/rag-prompt"), inlined.
RAG_PROMPT = ChatPromptTemplate.from_template(
    "You are an assistant for question-answering tasks. Use the following pieces "
    "of retrieved context to answer the question. If you don't know the answer, "
    "just say that you don't know. Use three sentences maximum and keep the "
    "answer concise.\n"
    "Question: {question}\n"
    "Context: {context}\n"
    "Answer:"
)


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def parse_query_list(text: str) -> list[str]:
    """Turn a model's multi-line answer into a clean list of queries.

    Smaller local models like to wrap lists in a preamble ("Here are five
    versions:") and number the items. Query-generation chains feed straight into
    a retriever, so the hygiene has to happen somewhere — doing it explicitly is
    more honest than pretending `split("\\n")` is enough.
    """
    queries = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[\.\)]|[-*\u2022])\s*", "", line).strip()
        if not line or line.endswith(":"):
            continue
        queries.append(line)
    return queries


def load_documents(url: str = BLOG_URL):
    """Fetch one blog post, keeping only the article body."""
    loader = WebBaseLoader(
        web_paths=(url,),
        bs_kwargs={
            "parse_only": bs4.SoupStrainer(
                class_=("post-content", "post-title", "post-header")
            )
        },
    )
    return loader.load()


def split_documents(docs, chunk_size: int = 300, chunk_overlap: int = 50):
    """Split on token counts rather than characters, so chunk_size lines up with
    what the embedding model and the context window actually measure."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)


def _persist_dir(collection: str) -> Path:
    """Namespace the index per provider and embedding model.

    Different embedding models produce different vector dimensions, so a single
    shared directory would break the moment RAG_PROVIDER changes.
    """
    model = getattr(rag_providers.embeddings, "model_name", None) or getattr(
        rag_providers.embeddings, "model", "unknown"
    )
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", f"{rag_providers.PROVIDER}-{model}").strip("-")
    return HERE / "chroma_db" / slug / collection


def get_vectorstore(collection: str = "rag-from-scratch", rebuild: bool = False):
    """Load the on-disk index, building it on first use."""
    persist_dir = _persist_dir(collection)
    exists = (persist_dir / "chroma.sqlite3").exists()

    store = Chroma(
        collection_name=collection,
        embedding_function=rag_providers.embeddings,
        persist_directory=str(persist_dir),
    )

    if rebuild or not exists:
        if rebuild and exists:
            store.reset_collection()
        splits = split_documents(load_documents())
        store.add_documents(splits)
        print(f"Indexed {len(splits)} chunks into {persist_dir}")
    else:
        print(f"Loaded existing index from {persist_dir}")

    return store


def get_retriever(k: int = 4, **kwargs):
    return get_vectorstore(**kwargs).as_retriever(search_kwargs={"k": k})
