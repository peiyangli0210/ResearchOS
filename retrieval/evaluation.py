"""Exact cosine ranking and per-query retrieval metrics. Python 3.10+."""

from collections.abc import Mapping, Sequence
from math import fsum, hypot, isfinite
from statistics import fmean
from typing import NamedTuple


Vector = Sequence[float]


class Scores(NamedTuple):
    """Store evaluation metrics for a single query."""

    precision: float
    recall: float
    rr: float


def _unit(v: Vector) -> list[float]:
    """Normalize one finite, nonzero vector."""

    length = hypot(*v)

    if not isfinite(length) or length == 0:
        raise ValueError(
            "Expected a finite, nonzero vector"
        )

    return [x / length for x in v]


def rank(
    query: Vector,
    docs: Mapping[str, Vector],
) -> list[str]:
    """Rank document IDs by descending cosine similarity."""

    q = _unit(query)

    scores = {}

    for doc_id, vector in docs.items():

        # Reject mismatched vector dimensions.
        pairs = zip(
            q,
            _unit(vector),
            strict=True,
        )

        # The dot product of unit vectors equals cosine similarity.
        scores[doc_id] = fsum(
            x * y for x, y in pairs
        )

    # Break equal-score ties deterministically by document ID.
    return sorted(
        scores,
        key=lambda doc_id: (
            -scores[doc_id],
            doc_id,
        ),
    )


def score(
    ranked: Sequence[str],
    gold: set[str],
    k: int,
) -> Scores:
    """Score a ranked list. Missing positions count as misses."""

    if type(k) is not int or k < 1 or not gold:
        raise ValueError(
            "Use a positive integer k and nonempty gold labels"
        )

    if len(set(ranked)) != len(ranked):
        raise ValueError(
            "Duplicate document IDs"
        )

    # Collect the one-based positions of relevant documents.
    hits = [
        pos
        for pos, doc_id in enumerate(
            ranked[:k],
            start=1,
        )
        if doc_id in gold
    ]

    # Use the first relevant result for reciprocal rank.
    rr = 1.0 / hits[0] if hits else 0.0

    return Scores(
        precision=len(hits) / k,
        recall=len(hits) / len(gold),
        rr=rr,
    )


if __name__ == "__main__":

    # Handcrafted vectors for testing the evaluator.
    docs = {
        "A": [3, 4],
        "B": [4, 3],
        "C": [0, 1],
        "D": [-1, 0],
        "E": [7, 24],
        "F": [24, 7],
    }

    # Each case contains a name, query vector and gold labels.
    cases = [
        ("memory", [1, 0], {"B", "E"}),
        ("rag", [0, 1], {"C"}),
        ("team", [1, -1], {"D"}),
    ]

    results = []

    for name, query, gold in cases:

        if not gold.issubset(docs):
            raise ValueError(
                "Gold ID missing from corpus"
            )

        ranked = rank(query, docs)

        row = score(ranked, gold, 3)

        results.append(row)

        print(name, ranked[:3], row)

    # Average reciprocal rank across all queries.
    print(
        f"MRR@3 = {fmean(row.rr for row in results):.3f}"
    )