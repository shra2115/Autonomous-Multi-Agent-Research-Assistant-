"""
Base class shared by all agents in the pipeline.

Each agent is a small, single-responsibility unit that takes the shared
ResearchState, does its job, and returns the (mutated) state. Keeping agents
stateless between calls and communicating only through ResearchState makes
the pipeline easy to test, reorder, parallelize, or extend with new agents.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from models import ResearchState


class BaseAgent(ABC):
    name: str = "BaseAgent"

    def __init__(self, llm):
        self.llm = llm

    @abstractmethod
    def run(self, state: ResearchState) -> ResearchState:
        """Execute this agent's responsibility and return the updated state."""
        raise NotImplementedError

    def _ask(self, system: str, user: str) -> str:
        """Convenience helper for a single-shot LLM call."""
        response = self.llm.invoke(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
        return response.content if hasattr(response, "content") else str(response)
