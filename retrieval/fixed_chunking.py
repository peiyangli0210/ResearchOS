"""Split text into fixed windows while preserving source positions."""

import re

from collections.abc import Iterator

from retrieval.chunk_search import Chunk


def window_ranges(
    n: int,
    size: int,
    overlap: int = 0,
) -> Iterator[tuple[int, int]]:
    """Yield [start, end) spans until the last unit is covered."""

    # Validate parameter types
    if any(type(x) is not int for x in (n, size, overlap)):
        raise ValueError("Expected integers")

    # Validate window configuration
    if n < 0 or not 0 <= overlap < size:
        raise ValueError(
            "Require n >= 0 and 0 <= overlap < size"
        )

    step = size - overlap

    for start in range(0, n, step):

        end = min(start + size, n)

        yield start, end

        # Avoid generating a redundant trailing window
        if end == n:
            break


def split_words(
    text: str,
    *,
    doc_id: str,
    page: int,
    section: str,
    size: int,
    overlap: int = 0,
    char_offset: int = 0,
) -> list[Chunk]:
    """Split a single section on one page into overlapping chunks."""

    # Validate the character offset
    if type(char_offset) is not int or char_offset < 0:
        raise ValueError(
            "Expected a non-negative integer char_offset"
        )

    # Find each word's original character boundaries
    spans = [
        match.span()
        for match in re.finditer(r"\S+", text)
    ]

    chunks = []

    # Generate overlapping word windows
    for lo, hi in window_ranges(
        len(spans),
        size,
        overlap,
    ):

        first = spans[lo][0]
        last = spans[hi - 1][1]

        # Generate a stable ID using source positions
        chunk_id = (
            f"{doc_id}#p{page}:"
            f"c{char_offset + first}-{char_offset + last}"
        )

        # Preserve original text and metadata
        chunk = Chunk(
            doc_id=doc_id,
            chunk_id=chunk_id,
            page=page,
            section=section,
            text=text[first:last],
        )

        chunks.append(chunk)

    return chunks