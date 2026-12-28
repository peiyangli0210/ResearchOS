"""Compare exact search, IVF and HNSW on the same queries at k=3."""

from functools import partial
from random import Random
from statistics import fmean
from time import perf_counter_ns

from ann_benchmark import Metrics, choose, percentile, recall_at_k
from retrieval.exact_search import ExactCosineIndex
from retrieval.hnsw_index import CosineHNSWIndex
from retrieval.ivf_index import CosineIVFIndex


def measure(docs, queries, searches):
    exact = ExactCosineIndex(docs)

    def run(fn, q):
        if fn is None:
            return exact.search_top_k(q, 3), len(docs)

        result = fn(q)
        return result.hits, result.docs_scored

    samples = {name: [] for name in searches}
    order = list(searches)

    rng = Random(7)

    for q in queries[:10]:
        for fn in searches.values():
            run(fn, q)

    for q in queries:
        gold = [h.doc_id for h in exact.search(q, 3)]

        rng.shuffle(order)

        for name in order:
            start = perf_counter_ns()

            hits, count = run(searches[name], q)

            ms = (perf_counter_ns() - start) / 1e6

            recall = recall_at_k(
                gold,
                [h.doc_id for h in hits],
                3
            )

            samples[name].append((recall, count, ms))

    report = {}

    for name, rows in samples.items():
        recalls, counts, times = zip(*rows)

        report[name] = Metrics(
            fmean(recalls),
            recalls.count(1.0) / len(rows),
            fmean(counts),
            percentile(times, 50),
            percentile(times, 95),
            percentile(times, 99),
        )

    return report


if __name__ == "__main__":
    rng = Random(42)

    def vector():
        return [rng.gauss(0, 1) for _ in range(12)]

    docs = {str(i): vector() for i in range(1000)}

    centers = {
        str(i): docs[str(i)]
        for i in range(16)
    }

    queries = [vector() for _ in range(2000)]

    ivf = CosineIVFIndex(docs, centers)

    graph = CosineHNSWIndex(docs)

    groups = [
        {
            f"IVF {p}": partial(ivf.search, nprobe=p)
            for p in (1, 2, 4, 6, 8, 12, 16)
        },
        {
            f"HNSW {e}": partial(graph.search, ef_search=e)
            for e in (3, 6, 8, 12, 16, 24, 32, 64)
        },
    ]

    tune = measure(
        docs,
        queries[:1000],
        {
            "Exact": None,
            **groups[0],
            **groups[1]
        }
    )

    for name, row in tune.items():
        print("Tune", name, row)

    selected = {"Exact": None}

    for group in groups:
        best = choose(
            {name: tune[name] for name in group},
            target=0.95
        )

        selected[best] = group[best]

    for name, row in measure(
        docs,
        queries[1000:],
        selected
    ).items():
        print("Holdout", name, row)