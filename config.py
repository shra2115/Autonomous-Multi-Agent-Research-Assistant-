"""
Central configuration for the Autonomous Multi-Agent Research Assistant.

Handles:
- Loading environment variables
- Auto-selecting an LLM provider, defaulting to a free local model via Ollama
  (no API key, no account, no cost) -- with Anthropic/OpenAI available as an
  optional, opt-in override if you'd rather use a hosted model.
- Building the embedding model used for the vector store (always local/free)
- Exposing tunable parameters (chunk size, retrieval depth, persistence paths)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # --- LLM provider selection ---
    # Leave both of these unset (the default) to run entirely for free on a
    # local Ollama model. Set one of them only if you specifically want to
    # use a paid hosted model instead.
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")

    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # --- Local LLM via Ollama (default, free, no API key) ---
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    # --- Embeddings (local, free, no API key required) ---
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # --- Vector store ---
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
    collection_name: str = os.getenv("CHROMA_COLLECTION", "research_assistant")

    # --- Retrieval / chunking ---
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k_retrieval: int = int(os.getenv("TOP_K_RETRIEVAL", "8"))

    # --- Research scope ---
    max_sub_queries: int = int(os.getenv("MAX_SUB_QUERIES", "4"))
    max_sources_per_query: int = int(os.getenv("MAX_SOURCES_PER_QUERY", "3"))
    max_chars_per_page: int = int(os.getenv("MAX_CHARS_PER_PAGE", "8000"))

    # --- Output ---
    reports_dir: str = os.getenv("REPORTS_DIR", "./reports")

    @property
    def active_provider(self) -> str:
        """
        Anthropic/OpenAI are opt-in overrides if a key is present; otherwise
        fall back to the free local Ollama model. This never raises -- there's
        always a usable default.
        """
        if self.anthropic_api_key:
            return "anthropic"
        if self.openai_api_key:
            return "openai"
        return "ollama"


settings = Settings()


def get_llm(temperature: float | None = None):
    """Return a chat model instance for whichever provider is configured."""
    temp = settings.llm_temperature if temperature is None else temperature
    provider = settings.active_provider

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.anthropic_model,
            temperature=temp,
            api_key=settings.anthropic_api_key,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            temperature=temp,
            api_key=settings.openai_api_key,
        )

    # Default: free local model via Ollama -- no API key needed.
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=temp,
    )


def get_embeddings():
    """Return a local, free embedding model (no API key needed)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.embedding_model_name)
