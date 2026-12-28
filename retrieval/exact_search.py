"""In-memory exact cosine search."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from heapq import heappush, heapreplace
from math import fsum, hypot, isfinite
from typing import NamedTuple


Vector = Sequence[float]


class Hit(NamedTuple):
    doc_id: str
    score: float


def _validate_k(k: int) -> None:
    """Validate the requested number of results."""

    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")


@dataclass(frozen=True, slots=True)
class _HeapEntry:
    """Keep the worst candidate at the heap root."""

    hit: Hit

    def __lt__(self, other: "_HeapEntry") -> bool:

        # Lower similarity means lower priority
        if self.hit.score != other.hit.score:
            return self.hit.score < other.hit.score

        # Evict the larger document ID first when scores tie
        return self.hit.doc_id > other.hit.doc_id


def select_top_k(
    hits: Iterable[Hit],
    k: int,
) -> list[Hit]:
    """Select the best K results using a bounded min-heap."""

    _validate_k(k)

    heap: list[_HeapEntry] = []

    for hit in hits:

        if not isfinite(hit.score):
            raise ValueError("A score must be finite")

        candidate = _HeapEntry(hit)

        # Fill the heap
        if len(heap) < k:
            heappush(heap, candidate)

        # Replace the worst retained candidate
        elif heap[0] < candidate:
            heapreplace(heap, candidate)

    # Sort only the remaining K results
    return [
        entry.hit
        for entry in sorted(heap, reverse=True)
    ]


def _normalize(vector: Vector) -> tuple[float, ...]:
    """Normalize a vector to unit length."""

    length = hypot(*vector)

    if length == 0 or not isfinite(length):
        raise ValueError(
            "Expected a finite, nonzero vector"
        )

    return tuple(
        value / length
        for value in vector
    )


class ExactCosineIndex:
    """In-memory cosine similarity index."""

    def __init__(
        self,
        docs: Mapping[str, Vector],
    ):
        self._rows: list[
            tuple[str, tuple[float, ...]]
        ] = []

        self._dimension: int | None = None

        for doc_id, vector in docs.items():

            # Normalize each document once
            unit = _normalize(vector)

            if self._dimension is None:
                self._dimension = len(unit)

            if len(unit) != self._dimension:
                raise ValueError(
                    f"Dimension mismatch for document {doc_id!r}"
                )

            self._rows.append((doc_id, unit))

    def iter_hits(
        self,
        query: Vector,
    ) -> Iterator[Hit]:
        """Generate document scores one at a time."""

        q = _normalize(query)

        if (
            self._dimension is not None
            and len(q) != self._dimension
        ):
            raise ValueError(
                "Query and document dimensions must match"
            )

        for doc_id, vector in self._rows:

            # Calculate the normalized dot product
            cosine = fsum(
                x * y
                for x, y in zip(q, vector, strict=True)
            )

            yield Hit(doc_id, cosine)

    def search(
        self,
        query: Vector,
        k: int = 3,
    ) -> list[Hit]:
        """Exact search using full sorting."""

        _validate_k(k)

        hits = list(self.iter_hits(query))

        hits.sort(
            key=lambda hit: (-hit.score, hit.doc_id)
        )

        return hits[:k]

    def search_top_k(
        self,
        query: Vector,
        k: int = 3,
    ) -> list[Hit]:
        """Exact search using a bounded min-heap."""

        return select_top_k(
            self.iter_hits(query),
            k,
        )