"""Choose boundaries while keeping page-relative character offsets."""

import re

from collections.abc import Callable
from math import fsum, hypot, isfinite

from retrieval.chunk_search import Chunk
from retrieval.fixed_chunking import window_ranges


Batch = Callable[[list[str]], list[list[float]]]


def _unit(v):
    """Normalize a vector to unit length."""

    length = hypot(*v)

    if not length or not isfinite(length):
        raise ValueError("Invalid sentence vector")

    return [x / length for x in v]


def _spans(lo, hi, cuts):
    """Generate spans using predefined split positions."""

    for i in range(lo + 1, hi):

        if i in cuts:
            yield lo, i
            lo = i

    yield lo, hi


def split_chunks(
    text: str,
    *,
    doc_id: str,
    page: int,
    section: str,
    size: int,
    strategy: str = "recursive",
    char_offset: int = 0,
    embed_batch: Batch | None = None,
    threshold: float = 0.7,
) -> list[Chunk]:

    # Validate configuration
    if strategy not in (
        "fixed",
        "sentence",
        "recursive",
        "semantic",
    ):
        raise ValueError("Unknown strategy")

    if type(size) is not int or size <= 0:
        raise ValueError("Expected a positive word limit")

    if type(char_offset) is not int or char_offset < 0:
        raise ValueError("Invalid source offset")

    if strategy == "semantic":

        if (
            not callable(embed_batch)
            or not -1 <= threshold <= 1
        ):
            raise ValueError(
                "Provide an encoder and a threshold in [-1, 1]"
            )

    # Preserve original word boundaries
    words = list(re.finditer(r"\S+", text))

    if not words:
        return []

    paragraphs = set()
    sentences = set()

    # Detect paragraph and sentence boundaries
    for i in range(1, len(words)):

        prev = words[i - 1]

        gap = text[prev.end():words[i].start()]

        if gap.count("\n") >= 2:
            paragraphs.add(i)

        if (
            prev.group().endswith((".", "!", "?"))
            or i in paragraphs
        ):
            sentences.add(i)

    def extract(a, b):
        """Recover the original text."""

        return text[
            words[a].start():words[b - 1].end()
        ]

    def divide(lo, hi, mode):

        # Fixed-size splitting
        if mode == "fixed":

            for a, b in window_ranges(hi - lo, size):
                yield lo + a, lo + b

            return

        # Recursive splitting
        if mode == "recursive":

            for a, b in _spans(lo, hi, paragraphs):

                if b - a <= size:
                    yield a, b

                else:
                    yield from divide(a, b, "sentence")

            return

        # Split overlong sentences before packing
        units = [
            span
            for a, b in _spans(lo, hi, sentences)
            for span in divide(a, b, "fixed")
        ]

        cuts = set()

        # Semantic boundary detection
        if mode == "semantic" and len(units) > 1:

            texts = [
                extract(a, b)
                for a, b in units
            ]

            rows = embed_batch(texts)

            if len(rows) != len(units):
                raise ValueError("Wrong vector count")

            vectors = [
                _unit(row)
                for row in rows
            ]

            # Compare adjacent sentence embeddings
            for i in range(1, len(vectors)):

                pairs = zip(
                    vectors[i - 1],
                    vectors[i],
                    strict=True,
                )

                similarity = fsum(
                    x * y
                    for x, y in pairs
                )

                if similarity < threshold:
                    cuts.add(i)

        # Greedily merge consecutive units
        start = lo

        for i, (a, b) in enumerate(units):

            if i in cuts or b - start > size:

                yield start, a

                start = a

        yield start, hi

    result = []

    # Convert word positions into original character offsets
    for a, b in divide(0, len(words), strategy):

        left = char_offset + words[a].start()

        right = char_offset + words[b - 1].end()

        key = f"{doc_id}#p{page}:c{left}-{right}"

        result.append(
            Chunk(
                doc_id=doc_id,
                chunk_id=key,
                page=page,
                section=section,
                text=extract(a, b),
            )
        )

    return result