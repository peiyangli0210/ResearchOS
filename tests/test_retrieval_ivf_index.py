import unittest

from math import fsum
from unittest.mock import patch

from cosine_search_demo import DOCS
from retrieval.exact_search import ExactCosineIndex
from retrieval.ivf_index import CosineIVFIndex


class IVFTests(unittest.TestCase):

    def setUp(self):

        centers = {
            "P1": [4, 3],
            "P2": [0, 1],
        }

        self.index = CosineIVFIndex(
            DOCS,
            centers,
        )

        self.exact = ExactCosineIndex(DOCS)

    # Test 1: One partition can contain all true neighbors
    def test_one_partition_can_be_enough(self):

        result = self.index.search([1, 0])

        self.assertEqual(
            result.partitions,
            ("P1",),
        )

        self.assertEqual(
            result.hits,
            self.exact.search([1, 0]),
        )

    # Test 2: An unvisited partition can contain a true neighbor
    def test_missing_neighbor(self):

        result = self.index.search(
            [3, 4],
            nprobe=1,
        )

        exact = self.exact.search([3, 4])

        self.assertEqual(
            [hit.doc_id for hit in result.hits],
            ["A", "B", "F"],
        )

        self.assertEqual(
            [hit.doc_id for hit in exact],
            ["A", "B", "E"],
        )

    # Test 3: Searching all partitions matches exact search
    def test_all_partitions_match_full_scan(self):

        queries = [
            [1, 0],
            [3, 4],
            [0, 1],
            [-1, 0],
        ]

        for query in queries:

            for k in (1, 3, 10):

                result = self.index.search(
                    query,
                    k=k,
                    nprobe=2,
                )

                self.assertEqual(
                    result.hits,
                    self.exact.search(query, k),
                )

                self.assertEqual(
                    result.docs_scored,
                    6,
                )

    # Test 4: Verify actual dot-product counts
    def test_dot_products_exclude_index_build(self):

        for probes, docs in [(1, 3), (2, 6)]:

            with patch(
                "retrieval.exact_search.fsum",
                wraps=fsum,
            ) as dot:

                result = self.index.search(
                    [3, 4],
                    nprobe=probes,
                )

                self.assertEqual(
                    result.docs_scored,
                    docs,
                )

                # Two centroid comparisons plus document comparisons
                self.assertEqual(
                    dot.call_count,
                    2 + docs,
                )

    # Test 5: Increasing k does not expand candidate partitions
    def test_k_does_not_expand_candidates(self):

        result = self.index.search(
            [3, 4],
            k=10,
            nprobe=1,
        )

        self.assertEqual(
            len(result.hits),
            3,
        )

    # Test 6: Handle an empty partition
    def test_empty_partition(self):

        index = CosineIVFIndex(
            {
                "A": [1, 0],
            },
            {
                "X": [1, 0],
                "Y": [0, 1],
            },
        )

        self.assertEqual(
            index.search([0, 1]).hits,
            [],
        )

    # Test 7: Reject invalid parameters
    def test_invalid_inputs(self):

        for n in (0, 3, True, 1.5):

            with self.assertRaises(ValueError):

                self.index.search(
                    [1, 0],
                    nprobe=n,
                )

        with self.assertRaises(ValueError):

            CosineIVFIndex(
                DOCS,
                {},
            )

        with self.assertRaises(ValueError):

            self.index.search(
                [1, 0, 0],
            )


if __name__ == "__main__":
    unittest.main()