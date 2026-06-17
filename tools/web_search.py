"""
Improved web search module for the Multi-Agent Research Assistant.

Features:
- DuckDuckGo search
- Trusted domain filtering
- Cleaner page extraction
- Removes irrelevant websites
- Better text quality for RAG
"""

from __future__ import annotations

import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

from config import settings
from models import SearchResult


# Trusted domains
TRUSTED_DOMAINS = [
    "who.int",
    "nih.gov",
    "pubmed.ncbi.nlm.nih.gov",
    "nature.com",
    "sciencedirect.com",
    "healthline.com",
    "mayoclinic.org",
    "webmd.com",
    "ncbi.nlm.nih.gov",
    "openai.com",
]

# Block junk domains
BLOCKED_DOMAINS = [
    "dictionary",
    "cambridge",
    "merriam-webster",
    "pinterest",
    "youtube",
    "facebook",
    "instagram",
    "tiktok",
    "linkedin",
]

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}


def is_valid_url(url: str) -> bool:
    """
    Filter irrelevant domains.
    """

    url = url.lower()

    for blocked in BLOCKED_DOMAINS:
        if blocked in url:
            return False

    return True


def search(
    query: str,
    max_results: int | None = None
) -> list[SearchResult]:
    """
    Run DuckDuckGo search.
    """

    max_results = (
        max_results
        or settings.max_sources_per_query
    )

    try:

        enhanced_query = (
            f"{query} healthcare AI medical research"
        )

        with DDGS() as ddgs:
            raw_results = list(
                ddgs.text(
                    enhanced_query,
                    max_results=max_results
                )
            )

    except Exception as exc:

        print(
            f"[web_search] search failed: {exc}"
        )

        return []

    results = []

    for r in raw_results:

        url = (
            r.get("href", "")
            or r.get("link", "")
        )

        if not url:
            continue

        if not is_valid_url(url):
            continue

        results.append(
            SearchResult(
                title=r.get("title", ""),
                url=url,
                snippet=r.get("body", ""),
            )
        )

    return results


def fetch_page_text(
    url: str,
    timeout: int = 10
) -> str:
    """
    Fetch webpage text cleanly.
    """

    try:

        response = requests.get(
            url,
            headers=_HEADERS,
            timeout=timeout,
        )

        response.raise_for_status()

    except Exception as exc:

        print(
            f"[web_search] fetch failed for "
            f"'{url}': {exc}"
        )

        return ""

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    # Remove unwanted tags
    for tag in soup([
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "noscript",
        "form",
        "svg",
        "img",
        "aside",
    ]):
        tag.decompose()

    # Extract text
    text = soup.get_text(
        separator=" ",
        strip=True
    )

    # Clean spaces
    text = " ".join(text.split())

    # Limit text size
    text = text[
        : settings.max_chars_per_page
    ]

    return text