"""Small shared helpers used across agents."""

from __future__ import annotations

import json
import re


def parse_json_response(text: str):
    """
    LLMs frequently wrap JSON in markdown code fences or add stray commentary.
    This strips the common noise and parses the first JSON object/array found.
    """
    cleaned = text.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned.strip(), flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned.strip()).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fallback: grab the largest [...] or {...} substring and try again.
    for pattern in (r"\[.*\]", r"\{.*\}"):
        match = re.search(pattern, cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not parse JSON from LLM response:\n{text[:500]}")
