"""Small cosine HNSW with simple nearest-neighbor pruning."""

from bisect import insort
from functools import cache
from heapq import heappop, heappush
from math import fsum
from random import Random
from typing import NamedTuple

from retrieval.exact_search import Hit, _normalize


class GraphResult(NamedTuple):
    hits: list[Hit]
    docs_scored: int
    expanded: list[list[str]]  # Top layer first.


class CosineHNSWIndex:
    def __init__(self, docs, m=8, ef_construction=40, seed=42):
        if type(m) is not int or type(ef_construction) is not int:
            raise ValueError("Expected integer construction parameters")

        if not docs or not 2 <= m <= ef_construction:
            raise ValueError("Need documents and 2 <= m <= ef_construction")

        self.vectors = {u: _normalize(v) for u, v in docs.items()}

        if len({len(v) for v in self.vectors.values()}) != 1:
            raise ValueError("Inconsistent dimensions")

        self.m = m
        self.ef_construction = ef_construction
        self.layers = []
        self.entry = None

        rng = Random(seed)

        for u in docs:
            height = 0

            while rng.random() < 1 / m:
                height += 1

            self._insert(u, height)

    def _ranker(self, q):
        # Reuse scores across layers, only for this vector.
        @cache
        def rank(u):
            pairs = zip(q, self.vectors[u], strict=True)
            return -fsum(x * y for x, y in pairs), u

        return rank

    @staticmethod
    def _layer(graph, entry, width, rank):
        # Smaller (-cosine, ID) is better.
        pending = [rank(entry)]
        best = pending.copy()
        seen = {entry}
        expanded = []

        while pending:
            item = heappop(pending)

            if len(best) == width and item > best[-1]:
                break

            u = item[1]
            expanded.append(u)

            for v in graph[u]:
                if v in seen:
                    continue

                seen.add(v)
                candidate = rank(v)

                if len(best) < width or candidate < best[-1]:
                    heappush(pending, candidate)
                    insort(best, candidate)

                    if len(best) > width:
                        best.pop()

        return best, expanded

    def _insert(self, u, height):
        rank = self._ranker(self.vectors[u])
        top = len(self.layers) - 1
        entry = self.entry

        for level in range(top, -1, -1):
            graph = self.layers[level]

            width = self.ef_construction if level <= height else 1

            best, _ = self._layer(graph, entry, width, rank)
            entry = best[0][1]

            if level > height:
                continue

            graph[u] = [v for _, v in best[:self.m]]

            for v in graph[u]:
                graph[v].append(u)

                # Prune each outgoing list independently.
                if len(graph[v]) > self.m:
                    graph[v].sort(key=self._ranker(self.vectors[v]))
                    graph[v].pop()

        if height > top:
            self.layers.extend(
                {u: []} for _ in range(height - top)
            )
            self.entry = u

    def search(self, query, k=3, ef_search=16):
        if (
            type(k) is not int
            or type(ef_search) is not int
            or not 1 <= k <= ef_search
        ):
            raise ValueError("Need integers with 1 <= k <= ef_search")

        rank = self._ranker(_normalize(query))
        entry = self.entry
        trace = []

        for level in range(len(self.layers) - 1, -1, -1):
            width = 1 if level else ef_search

            best, expanded = self._layer(
                self.layers[level],
                entry,
                width,
                rank
            )

            trace.append(expanded)
            entry = best[0][1]

        hits = [Hit(u, -neg) for neg, u in best[:k]]

        return GraphResult(
            hits,
            rank.cache_info().currsize,
            trace
        )