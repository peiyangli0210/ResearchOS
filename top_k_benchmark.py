"""Compare full sorting and min-heap retrieval."""

import argparse
import gc
import heapq
import random
import tracemalloc

from collections.abc import Iterable

from cosine_search_demo import DOCS, GOLD, QUERY
from retrieval.evaluation import score
from retrieval.exact_search import (
    ExactCosineIndex,
    Hit,
    select_top_k,
)


def top_k_scores(
    scores: Iterable[float],
    k: int,
) -> list[float]:
    """Select the largest K numeric scores."""

    if type(k) is not int or k < 1:
        raise ValueError(
            "k must be a positive integer"
        )

    heap = []

    for value in scores:

        if len(heap) < k:
            heapq.heappush(heap, value)

        elif value > heap[0]:
            heapq.heapreplace(heap, value)

    return sorted(heap, reverse=True)


def demo(k: int) -> None:
    """Compare full sorting with min-heap retrieval."""

    index = ExactCosineIndex(DOCS)

    # Full sorting baseline
    baseline = index.search(QUERY, k)

    # Heap optimization
    actual = index.search_top_k(QUERY, k)

    # Numeric top-k implementation
    values = top_k_scores(
        (
            hit.score
            for hit in index.iter_hits(QUERY)
        ),
        k,
    )

    # Verify correctness
    assert actual == baseline

    assert values == [
        hit.score for hit in actual
    ]

    metrics = score(
        [hit.doc_id for hit in actual],
        GOLD,
        k,
    )

    print("Full sort:", baseline)
    print("Min-heap: ", actual)
    print("Metrics:  ", metrics)


def measure_selection(
    n: int,
    k: int,
) -> None:
    """Compare peak memory usage."""

    def generate_hits():

        # Use a fixed seed for reproducibility
        rng = random.Random(42)

        for i in range(n):
            yield Hit(
                str(i),
                rng.uniform(-1.0, 1.0),
            )

    def full_sort():

        hits = list(generate_hits())

        hits.sort(
            key=lambda hit: (
                -hit.score,
                hit.doc_id,
            )
        )

        return hits[:k]

    def peak_bytes(fn):

        gc.collect()

        tracemalloc.start()

        try:
            result = fn()

            peak = tracemalloc.get_traced_memory()[1]

            return result, peak

        finally:
            tracemalloc.stop()

    # Measure full sorting
    baseline, full_peak = peak_bytes(full_sort)

    # Measure heap selection
    actual, heap_peak = peak_bytes(
        lambda: select_top_k(
            generate_hits(),
            k,
        )
    )

    assert actual == baseline

    print(
        f"N={n:,}, K={k}, "
        f"identical ranked hits: {actual == baseline}"
    )

    print("Peak traced Python allocations:")

    print(f"Full sort: {full_peak:,} bytes")

    print(f"Min-heap: {heap_peak:,} bytes")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--measure",
        type=int,
        default=0,
        metavar="N",
        help="Measure selection on N synthetic scores",
    )

    args = parser.parse_args()

    if args.k < 1 or args.measure < 0:
        parser.error(
            "Use k >= 1 and measure >= 0"
        )

    demo(args.k)

    if args.measure:
        measure_selection(
            args.measure,
            args.k,
        )