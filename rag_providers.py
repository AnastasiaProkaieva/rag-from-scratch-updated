"""Model backend selection for the Build Your RAG hands-on notebooks.

Every notebook imports `llm` and `embeddings` from here instead of hard-coding a
vendor. Switch backends by setting RAG_PROVIDER in .env:

    ollama  local models, no key, works offline          (default)
    gemini  Google AI Studio free tier, needs GOOGLE_API_KEY
    vertex  GCP Vertex AI, needs a billed project + ADC login

The architecture in the notebooks never changes when you switch. That is the
point: retrieval strategy and model choice are independent decisions.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("RAG_PROVIDER", "ollama").strip().lower()

# Cross-encoder used by the reranking notebook. This one runs in-process through
# sentence-transformers, which is safe there because reranking is a single
# sequential call. Embeddings deliberately do NOT use sentence-transformers: see
# get_embeddings below.
LOCAL_RERANK_MODEL = os.getenv("LOCAL_RERANK_MODEL", "BAAI/bge-reranker-base")


def _enable_tracing() -> None:
    """LangSmith tracing is opt-in and reads its own LANGSMITH_* variables.

    Nothing here is required for the notebooks to run; it only makes chain
    executions inspectable at https://smith.langchain.com.
    """
    if os.getenv("LANGSMITH_TRACING", "false").strip().lower() != "true":
        # Make sure a stale value in the shell cannot silently re-enable it.
        os.environ["LANGSMITH_TRACING"] = "false"
        return
    if not os.getenv("LANGSMITH_API_KEY"):
        print("LANGSMITH_TRACING=true but LANGSMITH_API_KEY is empty — tracing off.")
        os.environ["LANGSMITH_TRACING"] = "false"


def get_llm(temperature: float = 0.0, num_ctx: int | None = None):
    """`num_ctx` only applies to Ollama, which otherwise silently truncates.

    Ollama defaults to a 4096-token window regardless of what the model supports,
    and over-long prompts are cut without warning rather than raising. Anything
    that stuffs many chunks into a prompt needs to raise this deliberately.
    """
    if PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_CHAT_MODEL", "qwen3:8b"),
            temperature=temperature,
            num_ctx=num_ctx or int(os.getenv("OLLAMA_NUM_CTX", "8192")),
            # qwen3 emits <think> traces by default; they derail the RAG answers
            # we want to show on screen.
            reasoning=False,
        )

    if PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
            temperature=temperature,
        )

    if PROVIDER == "vertex":
        from langchain_google_vertexai import ChatVertexAI

        return ChatVertexAI(
            model_name=os.getenv("VERTEX_CHAT_MODEL", "gemini-2.5-flash"),
            temperature=temperature,
            project=os.getenv("GOOGLE_CLOUD_PROJECT"),
            location=os.getenv("GOOGLE_CLOUD_LOCATION", "europe-west1"),
        )

    raise ValueError(f"Unknown RAG_PROVIDER {PROVIDER!r}: use ollama, gemini or vertex.")


def get_embeddings():
    if PROVIDER == "ollama":
        from langchain_ollama import OllamaEmbeddings

        # Embedding runs in the Ollama server rather than in-process on purpose.
        # sentence-transformers/torch segfaults when driven from several threads,
        # and Multi-Query, RAG-Fusion and step-back all fan retrieval out in
        # parallel. Going over HTTP makes those paths thread-safe.
        return OllamaEmbeddings(model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"))

    if PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")
        )

    if PROVIDER == "vertex":
        from langchain_google_vertexai import VertexAIEmbeddings

        return VertexAIEmbeddings(
            model_name=os.getenv("VERTEX_EMBED_MODEL", "text-embedding-005"),
            project=os.getenv("GOOGLE_CLOUD_PROJECT"),
            location=os.getenv("GOOGLE_CLOUD_LOCATION", "europe-west1"),
        )

    raise ValueError(f"Unknown RAG_PROVIDER {PROVIDER!r}: use ollama, gemini or vertex.")


def check_tracing() -> str:
    """Verify the LangSmith key before a demo rather than during one.

    A key from an EU-region account is rejected by the default US endpoint with
    403, and the failure otherwise only surfaces as background ingest errors
    once traces start flowing.
    """
    if os.getenv("LANGSMITH_TRACING") != "true":
        return "LangSmith tracing is off."

    import httpx

    endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    try:
        response = httpx.get(
            f"{endpoint}/sessions",
            params={"limit": 1},
            headers={"x-api-key": os.environ["LANGSMITH_API_KEY"]},
            timeout=10,
        )
    except Exception as exc:  # noqa: BLE001
        return f"LangSmith unreachable at {endpoint}: {exc}"

    if response.status_code == 200:
        return f"LangSmith OK — tracing to {os.getenv('LANGSMITH_PROJECT')} at {endpoint}"
    if response.status_code == 403:
        other = (
            "https://api.smith.langchain.com"
            if "eu." in endpoint
            else "https://eu.api.smith.langchain.com"
        )
        return (
            f"LangSmith rejected the key at {endpoint} (403). "
            f"If the account was created in the other region, set "
            f"LANGSMITH_ENDPOINT={other}"
        )
    return f"LangSmith returned {response.status_code} at {endpoint}"


def describe() -> str:
    tracing = os.getenv("LANGSMITH_TRACING", "false") == "true"
    return (
        f"provider={PROVIDER}  "
        f"llm={getattr(llm, 'model', getattr(llm, 'model_name', '?'))}  "
        f"embeddings={type(embeddings).__name__}  "
        f"langsmith_tracing={tracing}"
    )


_enable_tracing()

llm = get_llm()
embeddings = get_embeddings()
