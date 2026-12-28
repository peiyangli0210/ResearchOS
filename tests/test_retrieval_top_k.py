"""Unit tests for heap-based Top-K retrieval."""

import math
import unittest

from itertools import permutations
from random import Random
from unittest.mock import patch

from cosine_search_demo import DOCS, QUERY
from top_k_benchmark import top_k_scores
from retrieval.exact_search import (
    ExactCosineIndex,
    Hit,
    select_top_k,
)


class HeapSearchTests(unittest.TestCase):

    def test_top_three_with_scores(self):

        index = ExactCosineIndex(DOCS)

        hits = index.search_top_k(QUERY, 3)

        self.assertEqual(
            hits,
            [
                Hit("F", 0.96),
                Hit("B", 0.80),
                Hit("A", 0.60),
            ],
        )

    def test_every_prefix(self):

        docs = {}

        expected_results = [
            "A",
            "BA",
            "BAC",
            "BAC",
            "BAE",
            "FBA",
        ]

        for (key, vec), expected in zip(
            DOCS.items(),
            expected_results,
            strict=True,
        ):
            docs[key] = vec

            index = ExactCosineIndex(docs)

            actual = index.search_top_k(QUERY)

            self.assertEqual(
                [hit.doc_id for hit in actual],
                list(expected),
            )

            self.assertEqual(
                actual,
                index.search(QUERY),
            )

    def test_equal_scores_for_every_input_order(self):

        for ids in permutations(["A", "AA", "B", "C"]):

            docs = {
                doc_id: [1, 0]
                for doc_id in ids
            }

            index = ExactCosineIndex(docs)

            self.assertEqual(
                index.search_top_k(QUERY, 2),
                [
                    Hit("A", 1.0),
                    Hit("AA", 1.0),
                ],
            )

    def test_tie_across_boundary(self):

        docs = {
            "Z": [1, 0],
            "C": [3, 4],
            "B": [3, 4],
            "A": [3, 4],
        }

        index = ExactCosineIndex(docs)

        self.assertEqual(
            index.search_top_k(QUERY, 3),
            [
                Hit("Z", 1.0),
                Hit("A", 0.6),
                Hit("B", 0.6),
            ],
        )

    def test_all_negative(self):

        hits = [
            Hit("A", -0.9),
            Hit("B", -0.7),
            Hit("C", -0.8),
            Hit("D", -1.0),
        ]

        actual = select_top_k(iter(hits), 2)

        self.assertEqual(
            actual,
            [hits[1], hits[2]],
        )

    def test_empty_or_short(self):

        empty_index = ExactCosineIndex({})

        self.assertEqual(
            empty_index.search_top_k(QUERY),
            [],
        )

        index = ExactCosineIndex(DOCS)

        self.assertEqual(
            index.search_top_k(QUERY, 7),
            index.search(QUERY, 7),
        )

    def test_bad_inputs(self):

        index = ExactCosineIndex(DOCS)

        for k in (0, -1, True, 1.1):

            with self.subTest(k=k):

                with self.assertRaises(ValueError):
                    index.search_top_k(QUERY, k)

        invalid_queries = [
            [0, 0],
            [1],
            [float("nan"), 1],
            [1, float("inf")],
        ]

        for query in invalid_queries:

            with self.subTest(query=query):

                with self.assertRaises(ValueError):
                    index.search_top_k(query)

        for value in (
            math.inf,
            -math.inf,
            math.nan,
        ):
            with self.assertRaises(ValueError):
                select_top_k(
                    iter([Hit("Z", value)]),
                    1,
                )

    def test_one_pass_full_scan(self):

        index = ExactCosineIndex(DOCS)

        for k in (1, 3, 6, 100):

            with patch(
                "retrieval.exact_search.fsum",
                wraps=math.fsum,
            ) as dot:

                index.search_top_k(QUERY, k)

                self.assertEqual(
                    dot.call_count,
                    len(DOCS),
                )

    def test_uses_lazy_stream_and_bounded_heap(self):

        from heapq import heappush, heapreplace

        sizes = []

        def track(operation):

            def checked(heap, item):

                result = operation(heap, item)

                sizes.append(len(heap))

                return result

            return checked

        def increasing_hits():

            for i in range(100):

                # Verify that each score is processed immediately
                self.assertEqual(len(sizes), i)

                yield Hit(str(i), i / 100)

        with (
            patch(
                "retrieval.exact_search.heappush",
                track(heappush),
            ),
            patch(
                "retrieval.exact_search.heapreplace",
                track(heapreplace),
            ),
        ):
            out = select_top_k(
                increasing_hits(),
                3,
            )

        # Heap size must never exceed k
        self.assertEqual(max(sizes), 3)

        self.assertEqual(
            [hit.doc_id for hit in out],
            ["99", "98", "97"],
        )

    def test_random_vectors_and_cutoffs(self):

        rng = Random(45)

        for dimension in (1, 2, 17):

            def vector():
                return [
                    rng.uniform(-1, 1)
                    for _ in range(dimension)
                ]

            docs = {
                str(i): vector()
                for i in range(57)
            }

            index = ExactCosineIndex(docs)

            for _ in range(10):

                query = vector()

                for k in (1, 2, 3, 10, 56, 57, 100):

                    self.assertEqual(
                        index.search_top_k(query, k),
                        index.search(query, k),
                    )

    def test_numeric_template(self):

        scores = [
            0.60,
            0.80,
            0.00,
            -1.00,
            0.28,
            0.96,
        ]

        self.assertEqual(
            top_k_scores(iter(scores), 3),
            [0.96, 0.80, 0.60],
        )

        self.assertEqual(
            top_k_scores([-2, -1, -1, -5], 2),
            [-1, -1],
        )

        self.assertEqual(
            top_k_scores([], 4),
            [],
        )

        with self.assertRaises(ValueError):
            top_k_scores(scores, 0)


if __name__ == "__main__":
    unittest.main()