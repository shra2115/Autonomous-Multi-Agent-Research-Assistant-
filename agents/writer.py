"""
WriterAgent
-----------
Takes verified claims and synthesizes them into a structured, readable
markdown research report -- the final deliverable of the pipeline.

Claims are pre-sorted by verdict/confidence so the LLM is composing prose
around an already-vetted set of facts rather than deciding from scratch
what's true, keeping the report grounded in the fact-checking step.
"""

from __future__ import annotations

import datetime as dt
import os
import re

from config import settings
from models import ResearchState, VerifiedClaim

from .base import BaseAgent

_VERDICT_ORDER = {"supported": 0, "partially_supported": 1, "unverified": 2, "contradicted": 3}

_SUMMARY_PROMPT = """Write a concise, neutral 3-4 sentence executive summary of the research \
topic below, based ONLY on the verified findings provided. Do not introduce facts that \
aren't in the findings. Do not editorialize beyond what the evidence supports.

Topic: {topic}

Verified findings:
{findings}"""


class WriterAgent(BaseAgent):
    name = "Writer"

    def run(self, state: ResearchState) -> ResearchState:
        state.note("Writer: composing executive summary")
        summary = self._write_summary(state.topic, state.verified_claims)

        state.note("Writer: assembling final report")
        state.report_markdown = self._assemble_report(state, summary)
        state.report_path = self._save_report(state.topic, state.report_markdown)
        state.note(f"Writer: report saved to {state.report_path}")
        return state

    def _write_summary(self, topic: str, claims: list[VerifiedClaim]) -> str:
        usable = [c for c in claims if c.verdict in ("supported", "partially_supported")]
        if not usable:
            return (
                "Insufficient corroborated evidence was found to summarize this topic "
                "with confidence. See the findings below for partial/unverified leads."
            )

        findings_text = "\n".join(f"- {c.text} (verdict: {c.verdict})" for c in usable)
        return self._ask(
            system="You write clear, neutral, factual research summaries.",
            user=_SUMMARY_PROMPT.format(topic=topic, findings=findings_text),
        ).strip()

    def _assemble_report(self, state: ResearchState, summary: str) -> str:
        claims_sorted = sorted(
            state.verified_claims,
            key=lambda c: (_VERDICT_ORDER.get(c.verdict, 9), -c.confidence),
        )

        lines: list[str] = []
        lines.append(f"# Research Report: {state.topic}")
        lines.append("")
        lines.append(f"_Generated {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}_")
        lines.append("")
        lines.append("## Executive Summary")
        lines.append("")
        lines.append(summary)
        lines.append("")
        lines.append("## Key Findings")
        lines.append("")

        if not claims_sorted:
            lines.append("_No claims could be extracted or verified for this topic._")
        for c in claims_sorted:
            badge = {
                "supported": "✅ Supported",
                "partially_supported": "🟡 Partially supported",
                "unverified": "⚪ Unverified",
                "contradicted": "🔴 Contradicted",
            }[c.verdict]
            lines.append(f"### {badge} (confidence: {c.confidence:.2f})")
            lines.append(f"{c.text}")
            lines.append("")
            lines.append(f"*Rationale:* {c.rationale}")
            if c.source_urls:
                src_list = ", ".join(f"[{i+1}]({u})" for i, u in enumerate(c.source_urls))
                lines.append(f"*Sources:* {src_list}")
            lines.append(f"*Corroborating source domains:* {c.corroborating_sources}")
            lines.append("")

        unverified_or_contradicted = [
            c for c in claims_sorted if c.verdict in ("unverified", "contradicted")
        ]
        if unverified_or_contradicted:
            lines.append("## Notes on Uncertainty")
            lines.append("")
            lines.append(
                "The following points lacked strong corroborating evidence or conflicted "
                "across sources, and should be treated with caution:"
            )
            lines.append("")
            for c in unverified_or_contradicted:
                lines.append(f"- {c.text} _(verdict: {c.verdict})_")
            lines.append("")

        all_urls = sorted({u for c in state.verified_claims for u in c.source_urls})
        if all_urls:
            lines.append("## Sources")
            lines.append("")
            for url in all_urls:
                lines.append(f"- {url}")
            lines.append("")

        return "\n".join(lines)

    def _save_report(self, topic: str, markdown: str) -> str:
        os.makedirs(settings.reports_dir, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:60] or "report"
        timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path = os.path.join(settings.reports_dir, f"{slug}-{timestamp}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(markdown)
        return path
