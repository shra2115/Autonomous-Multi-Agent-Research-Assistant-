"""
ResearchOrchestrator
---------------------
Coordinates the three specialized agents into a single end-to-end pipeline:

    Researcher  ->  FactChecker  ->  Writer

Each agent reads from and writes to a shared ResearchState object, so the
orchestrator itself stays simple -- it just sequences the work and owns the
shared vector store. This is intentionally a plain sequential pipeline rather
than a framework-managed graph, which keeps the control flow easy to read,
test, and reason about; swapping it for LangGraph later only requires
wrapping these same agent.run() calls as graph nodes.
"""

from __future__ import annotations

from agents.fact_checker import FactCheckerAgent
from agents.researcher import ResearcherAgent
from agents.writer import WriterAgent
from config import get_embeddings, get_llm, settings
from models import ResearchState
from rag.vector_store import VectorStore


class ResearchOrchestrator:
    def __init__(self, persist_directory: str | None = None, fresh_session: bool = True):
        llm = get_llm()
        embeddings = get_embeddings()

        self.vector_store = VectorStore(
            embeddings=embeddings,
            persist_directory=persist_directory or settings.chroma_persist_dir,
        )
        if fresh_session:
            # Avoid mixing evidence from unrelated past research sessions.
            self.vector_store.clear()

        self.researcher = ResearcherAgent(llm, self.vector_store)
        self.fact_checker = FactCheckerAgent(llm, self.vector_store)
        self.writer = WriterAgent(llm)

    def run(self, topic: str) -> ResearchState:
        state = ResearchState(topic=topic)
        state.note(f"Starting research pipeline for: '{topic}'")

        state = self.researcher.run(state)
        state = self.fact_checker.run(state)
        state = self.writer.run(state)

        state.note("Pipeline complete.")
        return state
