"""
Shared data models passed between agents in the pipeline.

Using pydantic models keeps the inter-agent contract explicit and validated,
and makes the whole pipeline state easy to log, serialize, or inspect.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""


class RetrievedChunk(BaseModel):
    content: str
    source_url: str
    score: float | None = None


class Claim(BaseModel):
    """A discrete factual statement extracted from gathered content."""

    text: str
    source_urls: list[str] = Field(default_factory=list)


class VerifiedClaim(BaseModel):
    """A claim after the fact-checking agent has assessed it."""

    text: str
    verdict: Literal["supported", "partially_supported", "unverified", "contradicted"]
    confidence: float  # 0.0 - 1.0
    rationale: str
    source_urls: list[str] = Field(default_factory=list)
    corroborating_sources: int = 0


class ResearchState(BaseModel):
    """Mutable state threaded through the multi-agent pipeline."""

    topic: str

    sub_queries: list[str] = Field(default_factory=list)
    search_results: list[SearchResult] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)

    claims: list[Claim] = Field(default_factory=list)
    verified_claims: list[VerifiedClaim] = Field(default_factory=list)

    report_markdown: str = ""
    report_path: str | None = None

    log: list[str] = Field(default_factory=list)

    def note(self, message: str) -> None:
        """Append a human-readable progress note (also useful for debugging/demo)."""
        self.log.append(message)
        print(f"[pipeline] {message}")
