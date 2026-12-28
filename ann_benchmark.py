"""Compare cosine IVF with an exact scan on the same queries."""

from math import ceil
from random import Random
from statistics import fmean
from time import perf_counter_ns
from typing import NamedTuple

from retrieval.exact_search import ExactCosineIndex
from retrieval.ivf_index import CosineIVFIndex


class Metrics(NamedTuple):
    recall: float
    complete: float
    mean_docs: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


def recall_at_k(exact_ids, ann_ids, k):
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    gold = set(exact_ids[:k])
    if len(gold) != k:
        raise ValueError("Expected k distinct reference IDs")
    return len(gold.intersection(ann_ids[:k])) / k


def percentile(values, p):
    # Nearest-rank percentile, using a zero-based list.
    if not values or not 0 < p <= 100:
        raise ValueError("Need samples and 0 < p <= 100")
    return sorted(values)[ceil(len(values) * p / 100) - 1]


def benchmark(docs, centers, queries, probes, k=3):
    if not queries or type(k) is not int or not 1 <= k <= len(docs):
        raise ValueError("Need queries and 1 <= k <= corpus size")

    exact = ExactCosineIndex(docs)
    ivf = CosineIVFIndex(docs, centers)

    # Full sorting supplies the reference, outside the timed region.
    gold = [[h.doc_id for h in exact.search(q, k)] for q in queries]

    def search(q, p):
        if p is None:
            return exact.search_top_k(q, k), len(docs)
        result = ivf.search(q, k=k, nprobe=p)
        return result.hits, result.docs_scored

    # None identifies the exact baseline. Warm up every configuration.
    samples = {p: [] for p in [None, *probes]}
    order = list(samples)

    for q in queries[:10]:
        for p in order:
            search(q, p)

    rng = Random(7)

    for q, expected in zip(queries, gold):
        rng.shuffle(order)

        for p in order:
            start = perf_counter_ns()
            hits, count = search(q, p)
            ms = (perf_counter_ns() - start) / 1_000_000

            ids = [h.doc_id for h in hits]
            samples[p].append((recall_at_k(expected, ids, k), count, ms))

    report = {}

    for p, rows in samples.items():
        recalls, counts, times = zip(*rows)

        report[p] = Metrics(
            fmean(recalls), recalls.count(1.0) / len(rows), fmean(counts),
            percentile(times, 50), percentile(times, 95), percentile(times, 99),
        )

    return report


def choose(report, target=0.95):
    eligible = [p for p, m in report.items() if m.recall >= target]
    return min(eligible, key=lambda p: report[p].p95_ms)


if __name__ == "__main__":
    rng = Random(42)

    def vector():
        return [rng.gauss(0, 1) for _ in range(12)]

    docs = {str(i): vector() for i in range(1000)}
    centers = {str(i): docs[str(i)] for i in range(16)}
    queries = [vector() for _ in range(2000)]

    tune = benchmark(docs, centers, queries[:1000], [1, 2, 4, 6, 8, 12, 16])

    for p, metrics in tune.items():
        print(p or "Exact", metrics)

    best = choose(tune)
    probes = [] if best is None else [best]

    test = benchmark(docs, centers, queries[1000:], probes)

    for p, metrics in test.items():
        print("Holdout", p or "Exact", metrics)