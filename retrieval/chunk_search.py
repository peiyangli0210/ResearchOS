"""Retrieve source passages with the same backends as Day 5."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NamedTuple

from retrieval.paper_search import Docs, Embedder, Search, exact


@dataclass(frozen=True, slots=True)
class Chunk:
    doc_id: str
    chunk_id: str
    page: int
    section: str
    text: str

    def __post_init__(self) -> None:
        fields = (
            self.doc_id,
            self.chunk_id,
            self.section,
            self.text,
        )

        # Validate required fields
        if any(
            not isinstance(s, str) or not s.strip()
            for s in fields
        ):
            raise ValueError(
                "Expected nonblank IDs, section and text"
            )

        # Validate page number
        if type(self.page) is not int or self.page < 1:
            raise ValueError("Page numbers start at 1")


class ChunkHit(NamedTuple):
    chunk: Chunk
    score: float


class ChunkSearch:

    def __init__(
        self,
        chunks: Iterable[Chunk],
        encoder: Embedder,
        build: Callable[[Docs], Search] = exact,
    ):
        # Store original chunks for metadata retrieval
        self._chunks: dict[str, Chunk] = {}

        for chunk in chunks:

            # Prevent duplicate chunk IDs
            if chunk.chunk_id in self._chunks:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk.chunk_id}"
                )

            self._chunks[chunk.chunk_id] = chunk

        if not self._chunks:
            raise ValueError("Expected at least one chunk")

        self._encoder = encoder

        # Extract original text from each chunk
        texts = [
            c.text
            for c in self._chunks.values()
        ]

        # Generate embeddings in batch
        rows = encoder.embed_batch(texts)

        # Map chunk IDs to embedding vectors
        vectors: Docs = dict(
            zip(self._chunks, rows, strict=True)
        )

        # Build the vector index once
        self._search = build(vectors)

    def retrieve(
        self,
        query: str,
        limit: int = 3,
    ) -> list[ChunkHit]:

        # Validate query
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Expected a nonblank query")

        # Validate result limit
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError(
                "Expected an integer limit from 1 to 20"
            )

        # Generate query embedding
        query_vector = self._encoder.embed(query)

        # Search the vector index
        hits = self._search(query_vector, limit)

        # Recover original chunks and metadata
        # The index uses doc_id as its generic key
        return [
            ChunkHit(
                self._chunks[hit.doc_id],
                hit.score,
            )
            for hit in hits
        ]