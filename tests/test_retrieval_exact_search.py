"""Unit tests for exact cosine search."""

import unittest

from math import fsum
from random import Random
from unittest.mock import patch

from cosine_search_demo import DOCS, GOLD, QUERY
from retrieval.evaluation import rank, score
from retrieval.exact_search import ExactCosineIndex, Hit


class ExactSearchTests(unittest.TestCase):

    def test_last_document_changes_top_three(self):

        partial = dict(list(DOCS.items())[:5])

        self.assertEqual(
            rank(QUERY, partial)[:3],
            ["B", "A", "E"],
        )

        hits = ExactCosineIndex(DOCS).search(
            QUERY,
            k=3,
        )

        self.assertEqual(
            hits,
            [
                Hit("F", 0.96),
                Hit("B", 0.80),
                Hit("A", 0.60),
            ],
        )

        ids = [hit.doc_id for hit in hits]

        self.assertEqual(
            score(ids, GOLD, 3),
            (1 / 3, 1 / 2, 1 / 2),
        )

    def test_k_does_not_limit_scoring(self):

        index = ExactCosineIndex(DOCS)

        for k in (1, 3, 6):

            with self.subTest(k=k):

                with patch(
                    "retrieval.exact_search.fsum",
                    wraps=fsum,
                ) as dot:

                    self.assertEqual(
                        len(index.search(QUERY, k)),
                        k,
                    )

                    self.assertEqual(
                        dot.call_count,
                        len(DOCS),
                    )

    def test_tie_at_cutoff(self):

        index = ExactCosineIndex({
            "B": [4, 0],
            "A": [1, 0],
        })

        self.assertEqual(
            index.search(QUERY, k=1),
            [Hit("A", 1.0)],
        )

    def test_empty_and_short_corpus(self):

        self.assertEqual(
            ExactCosineIndex({}).search(QUERY, 3),
            [],
        )

        index = ExactCosineIndex({
            "D": [-1, 0],
        })

        self.assertEqual(
            index.search(QUERY, 3),
            [Hit("D", -1.0)],
        )

    def test_does_not_alias_input(self):

        docs = {"A": [1, 0]}

        index = ExactCosineIndex(docs)

        # Mutating the original input must not affect the index
        docs["A"][0] = -1

        self.assertEqual(
            index.search(QUERY, 1),
            [Hit("A", 1.0)],
        )

    def test_invalid_k(self):

        index = ExactCosineIndex(DOCS)

        for k in (0, -1, True, 1.5):

            with self.subTest(k=k):

                with self.assertRaises(ValueError):
                    index.search(QUERY, k)

    def test_bad_vectors_and_dimensions(self):

        index = ExactCosineIndex(DOCS)

        invalid_vectors = [
            [],
            [1],
            [0, 0],
            [float("nan"), 1],
            [1, float("inf")],
        ]

        for v in invalid_vectors:

            with self.subTest(vector=v):

                with self.assertRaises(ValueError):
                    ExactCosineIndex({
                        "A": [1, 0],
                        "B": v,
                    })

                with self.assertRaises(ValueError):
                    index.search(v, 1)

    def test_matches_reference_ranking_on_repeated_queries(self):

        rng = Random(42)

        docs = {
            str(i): [
                rng.uniform(-1, 1)
                for _ in range(8)
            ]
            for i in range(30)
        }

        index = ExactCosineIndex(docs)

        for _ in range(5):

            query = [
                rng.uniform(-1, 1)
                for _ in range(8)
            ]

            expected = rank(query, docs)

            for k in (1, 3, 10, 30, 31):

                ids = [
                    hit.doc_id
                    for hit in index.search(query, k)
                ]

                self.assertEqual(
                    ids,
                    expected[:k],
                )


if __name__ == "__main__":
    unittest.main()