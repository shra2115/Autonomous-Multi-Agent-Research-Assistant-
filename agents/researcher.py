"""
ResearcherAgent
---------------
Responsible for gathering raw information about the research topic:

1. Ask the LLM to break the topic into a handful of focused sub-queries.
2. Run each sub-query through web search and fetch the resulting pages.
3. Chunk and embed that text into the vector store (this is the "R" in RAG --
   building a retrievable knowledge base specific to this research session).
4. Pull back the most relevant chunks for the original topic via semantic search.
5. Ask the LLM to distill those chunks into a list of discrete, sourced factual claims.
"""

from __future__ import annotations

from config import settings
from models import Claim, ResearchState, RetrievedChunk
from rag.document_loader import chunk_page
from rag.vector_store import VectorStore
from tools import web_search
from utils import parse_json_response

from .base import BaseAgent

_QUERY_PLANNING_PROMPT = """You are a research planning assistant. Given a research topic, \
produce {n} distinct, specific web search queries that together would surface a well-rounded, \
factual understanding of the topic (different angles: definitions, recent developments, \
data/statistics, expert opinion, counterpoints).

Respond with ONLY a JSON array of strings, no commentary. Example:
["query one", "query two", "query three"]

Topic: {topic}"""

_CLAIM_EXTRACTION_PROMPT = """You are a meticulous research analyst. Below are excerpts \
retrieved from several web sources about: "{topic}"

Extract a list of distinct, specific, factual claims supported by these excerpts. \
Each claim should be a single self-contained sentence. Avoid vague generalities, \
opinions, or marketing language. Note which source URL(s) support each claim.

Respond with ONLY a JSON array of objects in this exact shape, no commentary:
[{{"text": "claim sentence", "source_urls": ["https://..."]}}]

Excerpts:
{excerpts}"""


class ResearcherAgent(BaseAgent):
    name = "Researcher"

    def __init__(self, llm, vector_store: VectorStore):
        super().__init__(llm)
        self.vector_store = vector_store

    def run(self, state: ResearchState) -> ResearchState:
        state.note(f"Researcher: planning sub-queries for '{state.topic}'")
        state.sub_queries = self._plan_queries(state.topic)

        for query in state.sub_queries:
            state.note(f"Researcher: searching -> {query}")
            results = web_search.search(query)
            state.search_results.extend(results)

            for result in results:
                if not result.url:
                    continue
                page_text = web_search.fetch_page_text(result.url)
                if not page_text:
                    continue
                docs = chunk_page(page_text, source_url=result.url, title=result.title)
                self.vector_store.add_documents(docs)

        state.note("Researcher: retrieving most relevant indexed content")
        hits = self.vector_store.similarity_search(state.topic, k=settings.top_k_retrieval)
        for doc, score in hits:
            state.retrieved_chunks.append(
                RetrievedChunk(
                    content=doc.page_content,
                    source_url=doc.metadata.get("source_url", ""),
                    score=score,
                )
            )

        state.note("Researcher: extracting factual claims from retrieved content")
        state.claims = self._extract_claims(state.topic, state.retrieved_chunks)
        state.note(f"Researcher: extracted {len(state.claims)} candidate claims")
        return state

    def _plan_queries(self, topic: str) -> list[str]:
        n = settings.max_sub_queries
        raw = self._ask(
            system="You produce only valid JSON, never prose.",
            user=_QUERY_PLANNING_PROMPT.format(n=n, topic=topic),
        )
        try:
            queries = parse_json_response(raw)
            queries = [q for q in queries if isinstance(q, str) and q.strip()]
        except ValueError:
            queries = [topic]
        return queries[:n] or [topic]

    def _extract_claims(self, topic: str, retrieved_chunks: list[RetrievedChunk]) -> list[Claim]:
        if not retrieved_chunks:
            return []

        excerpts = "\n\n".join(
            f"[Source: {c.source_url}]\n{c.content}" for c in retrieved_chunks
        )
        raw = self._ask(
            system="You produce only valid JSON, never prose.",
            user=_CLAIM_EXTRACTION_PROMPT.format(topic=topic, excerpts=excerpts),
        )
        try:
            parsed = parse_json_response(raw)
        except ValueError:
            return []

        claims = []
        for item in parsed:
            if isinstance(item, dict) and item.get("text"):
                claims.append(
                    Claim(text=item["text"], source_urls=item.get("source_urls", []))
                )
        return claims
