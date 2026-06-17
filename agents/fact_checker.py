"""
FactCheckerAgent
-----------------
Takes the candidate claims the Researcher extracted and verifies each one
against the retrieved evidence before it's allowed into the final report.

For every claim:
1. Re-run a targeted semantic search for that specific claim text (rather than
   relying only on the broader topic-level retrieval) to find its strongest
   supporting/contradicting evidence.
2. Count how many distinct source domains corroborate it (simple cross-source
   consistency heuristic).
3. Ask the LLM to weigh the evidence and assign a verdict + confidence score,
   grounded in the actual retrieved text (not the model's own prior knowledge).
"""

from __future__ import annotations

from urllib.parse import urlparse

from models import Claim, ResearchState, VerifiedClaim
from rag.vector_store import VectorStore
from utils import parse_json_response

from .base import BaseAgent

_VERIFICATION_PROMPT = """You are a rigorous fact-checker. Assess the CLAIM below using \
ONLY the EVIDENCE provided -- do not rely on outside/prior knowledge, and do not assume \
the claim is true just because it was stated.

CLAIM: {claim}

EVIDENCE (retrieved from web sources):
{evidence}

Decide a verdict:
- "supported": evidence clearly backs the claim
- "partially_supported": evidence backs part of the claim or backs it with caveats
- "unverified": evidence is insufficient or absent to judge either way
- "contradicted": evidence conflicts with the claim

Respond with ONLY a JSON object in this exact shape, no commentary:
{{"verdict": "supported|partially_supported|unverified|contradicted", \
"confidence": 0.0, "rationale": "one or two sentence justification grounded in the evidence"}}"""


class FactCheckerAgent(BaseAgent):
    name = "FactChecker"

    def __init__(self, llm, vector_store: VectorStore):
        super().__init__(llm)
        self.vector_store = vector_store

    def run(self, state: ResearchState) -> ResearchState:
        state.note(f"FactChecker: verifying {len(state.claims)} claims")
        for claim in state.claims:
            verified = self._verify_claim(claim)
            state.verified_claims.append(verified)

        supported = sum(1 for c in state.verified_claims if c.verdict == "supported")
        state.note(
            f"FactChecker: {supported}/{len(state.verified_claims)} claims fully supported"
        )
        return state

    def _verify_claim(self, claim: Claim) -> VerifiedClaim:
        hits = self.vector_store.similarity_search(claim.text, k=5)
        evidence_text = "\n\n".join(
            f"[{doc.metadata.get('source_url', 'unknown')}]\n{doc.page_content}"
            for doc, _score in hits
        ) or "(no relevant evidence retrieved)"

        evidence_domains = {
            urlparse(doc.metadata.get("source_url", "")).netloc
            for doc, _score in hits
            if doc.metadata.get("source_url")
        }
        all_domains = evidence_domains | {urlparse(u).netloc for u in claim.source_urls if u}

        raw = self._ask(
            system="You produce only valid JSON, never prose.",
            user=_VERIFICATION_PROMPT.format(claim=claim.text, evidence=evidence_text),
        )

        try:
            parsed = parse_json_response(raw)
            verdict = parsed.get("verdict", "unverified")
            confidence = float(parsed.get("confidence", 0.0))
            rationale = parsed.get("rationale", "")
        except (ValueError, TypeError):
            verdict, confidence, rationale = "unverified", 0.0, "Could not parse verification."

        if verdict not in {"supported", "partially_supported", "unverified", "contradicted"}:
            verdict = "unverified"
        confidence = max(0.0, min(1.0, confidence))

        return VerifiedClaim(
            text=claim.text,
            verdict=verdict,
            confidence=confidence,
            rationale=rationale,
            source_urls=claim.source_urls,
            corroborating_sources=len(all_domains),
        )
