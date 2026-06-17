"""
Thin wrapper around a Chroma vector store.

Keeping this isolated means the rest of the codebase (and the test suite)
never needs to know which vector database is underneath.
"""

from __future__ import annotations

from langchain_core.documents import Document
from config import settings


class VectorStore:

    def __init__(
        self,
        embeddings,
        persist_directory: str | None = None,
        collection_name: str | None = None,
    ):
        from langchain_chroma import Chroma

        self._chroma = Chroma(
            collection_name=collection_name or settings.collection_name,
            embedding_function=embeddings,
            persist_directory=persist_directory or settings.chroma_persist_dir,
        )

    def add_documents(self, documents: list[Document]) -> int:
        """
        Add documents to ChromaDB.
        """
        if not documents:
            return 0

        self._chroma.add_documents(documents)

        return len(documents)

    def similarity_search(
        self,
        query: str,
        k: int | None = None,
    ) -> list[tuple[Document, float]]:
        """
        Returns:
            [
                (Document, relevance_score),
                ...
            ]

        Relevance score:
            1.0 = highly relevant
            0.0 = irrelevant
        """

        k = k or settings.top_k_retrieval

        try:
            results = self._chroma.similarity_search_with_score(
                query,
                k=k
            )

            processed_results = []

            for doc, distance in results:

                # Convert distance -> relevance
                relevance = 1.0 / (1.0 + float(distance))

                # Filter weak matches
                if relevance >= 0.50:
                    processed_results.append(
                        (doc, round(relevance, 4))
                    )

            processed_results.sort(
                key=lambda x: x[1],
                reverse=True
            )

            return processed_results

        except Exception as e:
            print(f"[VectorStore Error] {e}")
            return []

    def clear(self) -> None:
        """
        Remove all documents from collection.
        """

        try:
            data = self._chroma.get()

            ids = data.get("ids", [])

            if ids:
                self._chroma.delete(ids=ids)

                print(
                    f"[VectorStore] Deleted {len(ids)} documents."
                )

        except Exception as e:
            print(f"[VectorStore Clear Error] {e}")