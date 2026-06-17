"""
Tests for the multi-agent pipeline.

These tests use LangChain's fake chat model and fake embeddings so the
pipeline's *logic* (state passing, JSON parsing, report assembly, claim
sorting) can be verified with zero API calls and zero network access.
Swap in a real LLM via config.get_llm() for an end-to-end smoke test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.embeddings import FakeEmbeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agents.fact_checker import FactCheckerAgent
from agents.writer import WriterAgent
from models import Claim, ResearchState, RetrievedChunk, VerifiedClaim
from rag.document_loader import chunk_page
from rag.vector_store import VectorStore
from utils import parse_json_response


@pytest.fixture()
def fake_vector_store(tmp_path):
    embeddings = FakeEmbeddings(size=32)
    store = VectorStore(
        embeddings=embeddings,
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )
    docs = chunk_page(
        "Solid-state batteries use a solid electrolyte instead of a liquid one, "
        "which can improve energy density and safety.",
        source_url="https://example.com/batteries",
        title="Battery Tech",
    )
    store.add_documents(docs)
    return store


def test_parse_json_response_handles_code_fences():
    raw = '```json\n[{"text": "a"}, {"text": "b"}]\n```'
    parsed = parse_json_response(raw)
    assert parsed == [{"text": "a"}, {"text": "b"}]


def test_parse_json_response_handles_plain_json():
    raw = '{"verdict": "supported", "confidence": 0.9}'
    parsed = parse_json_response(raw)
    assert parsed["verdict"] == "supported"


def test_chunk_page_attaches_metadata():
    docs = chunk_page("Some long piece of text. " * 50, source_url="https://x.com", title="T")
    assert len(docs) >= 1
    assert all(d.metadata["source_url"] == "https://x.com" for d in docs)


def test_vector_store_round_trip(fake_vector_store):
    hits = fake_vector_store.similarity_search("solid-state batteries", k=1)
    assert len(hits) == 1
    doc, score = hits[0]
    assert "solid electrolyte" in doc.page_content


def test_fact_checker_produces_valid_verdict(fake_vector_store):
    fake_response = json.dumps(
        {
            "verdict": "supported",
            "confidence": 0.85,
            "rationale": "The evidence directly states this.",
        }
    )
    llm = FakeListChatModel(responses=[fake_response])
    agent = FactCheckerAgent(llm, fake_vector_store)

    state = ResearchState(topic="solid-state batteries")
    state.claims = [
        Claim(text="Solid-state batteries use a solid electrolyte.", source_urls=["https://example.com/batteries"])
    ]

    result_state = agent.run(state)
    assert len(result_state.verified_claims) == 1
    vc = result_state.verified_claims[0]
    assert vc.verdict == "supported"
    assert 0.0 <= vc.confidence <= 1.0


def test_fact_checker_falls_back_gracefully_on_bad_json(fake_vector_store):
    llm = FakeListChatModel(responses=["not valid json at all"])
    agent = FactCheckerAgent(llm, fake_vector_store)

    state = ResearchState(topic="solid-state batteries")
    state.claims = [Claim(text="Some claim.", source_urls=[])]

    result_state = agent.run(state)
    assert result_state.verified_claims[0].verdict == "unverified"


def test_writer_assembles_report_with_sections():
    llm = FakeListChatModel(responses=["This is a concise executive summary."])
    agent = WriterAgent(llm)

    state = ResearchState(topic="Solid-state batteries")
    state.verified_claims = [
        VerifiedClaim(
            text="Solid-state batteries improve safety.",
            verdict="supported",
            confidence=0.9,
            rationale="Multiple sources agree.",
            source_urls=["https://example.com/batteries"],
            corroborating_sources=2,
        ),
        VerifiedClaim(
            text="Solid-state batteries will fully replace lithium-ion by 2026.",
            verdict="unverified",
            confidence=0.1,
            rationale="No supporting evidence retrieved.",
            source_urls=[],
            corroborating_sources=0,
        ),
    ]

    result_state = agent.run(state)
    assert "# Research Report: Solid-state batteries" in result_state.report_markdown
    assert "Executive Summary" in result_state.report_markdown
    assert "Key Findings" in result_state.report_markdown
    assert "Notes on Uncertainty" in result_state.report_markdown
    assert result_state.report_path is not None
    assert Path(result_state.report_path).exists()


def test_retrieved_chunk_model_round_trip():
    chunk = RetrievedChunk(content="text", source_url="https://x.com", score=0.5)
    assert chunk.source_url == "https://x.com"


def test_default_provider_is_local_ollama_with_no_keys(monkeypatch):
    """Confirms the project requires no API keys out of the box."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    import importlib

    import config as config_module

    importlib.reload(config_module)
    try:
        assert config_module.settings.active_provider == "ollama"
    finally:
        importlib.reload(config_module)  # restore real env-derived settings
