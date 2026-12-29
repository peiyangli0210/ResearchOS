"""Compare chunk boundaries using a synthetic sentence and a lexical encoder."""

import re

from collections import Counter

from retrieval.chunk_search import ChunkSearch
from retrieval.fixed_chunking import split_words


TEXT = (
    "We used chunks of 100 words without "
    "overlap in this retrieval experiment."
)

QUESTION = (
    "How many words per chunk and was there any overlap?"
)

EVIDENCE = "100 words without overlap"


def terms(text: str) -> list[str]:
    """Extract normalized words."""

    return re.findall(
        r"\w+",
        text.casefold(),
    )


class CountEncoder:
    """Use a shared vocabulary for documents and queries."""

    def __init__(self, source: str):

        # Build a shared vocabulary
        self.vocab = sorted(
            set(terms(source))
        )

    def embed(self, text: str) -> list[float]:

        # Count occurrences of each word
        counts = Counter(terms(text))

        # Convert word frequencies into a vector
        vector = [
            float(counts[t])
            for t in self.vocab
        ]

        # Prevent zero-vector normalization
        if not any(vector):
            raise ValueError(
                "No known terms in this text"
            )

        return vector

    def embed_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return [
            self.embed(text)
            for text in texts
        ]


def run(
    size: int = 6,
    overlap: int = 2,
) -> None:

    # Split the original document
    chunks = split_words(
        TEXT,
        doc_id="demo-v1",
        page=1,
        section="Setup",
        size=size,
        overlap=overlap,
    )

    print(
        f"size={size}  "
        f"overlap={overlap}  "
        f"step={size - overlap}"
    )

    # Display generated chunks
    for i, chunk in enumerate(chunks, 1):

        print(f"  C{i}  {chunk.text}")

    # Build the vector search index
    search = ChunkSearch(
        chunks,
        CountEncoder(TEXT),
    )

    # Retrieve the most relevant chunk
    hit = search.retrieve(
        QUESTION,
        limit=1,
    )[0]

    print(
        f"  Top 1: {hit.chunk.text}  "
        f"cosine={hit.score:.3f}"
    )

    # Check whether chunking preserves the evidence
    print(
        "  Full phrase in any chunk:",
        any(EVIDENCE in c.text for c in chunks),
    )

    # Check whether retrieval returns the evidence
    print(
        "  Full phrase in Top 1:",
        EVIDENCE in hit.chunk.text,
    )

    # Measure total processing cost in words
    print(
        "  Total words indexed:",
        sum(len(c.text.split()) for c in chunks),
    )


if __name__ == "__main__":

    print(QUESTION)

    for amount in (0, 1, 2):

        run(
            size=6,
            overlap=amount,
        )