"""
Turns raw scraped text into chunked, metadata-tagged LangChain Documents
ready for embedding and storage in the vector store.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_page(text: str, source_url: str, title: str = "") -> list[Document]:
    """Split a single page's text into overlapping chunks with source metadata."""
    text = text.strip()
    if not text:
        return []

    chunks = _splitter.split_text(text)
    return [
        Document(
            page_content=chunk,
            metadata={"source_url": source_url, "title": title},
        )
        for chunk in chunks
    ]
