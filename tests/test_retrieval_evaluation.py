"""Offline regression tests for ranking and scoring."""

import unittest

from retrieval.evaluation import rank, score


class RetrievalTests(unittest.TestCase):

    def test_cosine_not_raw_dot_product(self):
        """Verify normalization before ranking."""

        docs = {
            "A": [30, 40],
            "B": [4, 3],
        }

        self.assertEqual(
            rank([1, 0], docs),
            ["B", "A"],
        )

    def test_ties_use_id(self):
        """Verify deterministic tie-breaking."""

        docs = {
            "B": [1, 0],
            "A": [2, 0],
        }

        self.assertEqual(
            rank([1, 0], docs),
            ["A", "B"],
        )

    def test_cutoff(self):
        """Verify precision, recall and reciprocal rank."""

        ids = list("FBAECD")

        gold = {"B", "E"}

        self.assertEqual(
            score(ids, gold, 3),
            (1 / 3, 1 / 2, 1 / 2),
        )

        self.assertEqual(
            score(ids, gold, 4),
            (1 / 2, 1, 1 / 2),
        )

    def test_miss(self):
        """Verify queries with no relevant results."""

        self.assertEqual(
            score(["A", "B"], {"B"}, 1),
            (0, 0, 0),
        )

        self.assertEqual(
            score([], {"B"}, 3),
            (0, 0, 0),
        )

    def test_short_list(self):
        """Count missing result positions as misses."""

        self.assertEqual(
            score(["B"], {"B"}, 3),
            (1 / 3, 1, 1),
        )

    def test_bad_vectors(self):
        """Reject zero, invalid and mismatched vectors."""

        for v in (
            [0, 0],
            [1],
            [float("nan"), 1],
            [float("inf"), 0],
        ):
            with self.subTest(v=v):
                with self.assertRaises(ValueError):
                    rank([1, 0], {"A": v})

    def test_bad_labels_or_cutoff(self):
        """Reject duplicate IDs and invalid evaluation inputs."""

        for args in [
            (["B", "B"], {"B"}, 2),
            (["B"], set(), 1),
            (["B"], {"B"}, 0),
            (["B"], {"B"}, True),
        ]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    score(*args)


if __name__ == "__main__":
    unittest.main()