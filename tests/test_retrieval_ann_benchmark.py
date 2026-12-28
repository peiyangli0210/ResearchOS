import unittest

from ann_benchmark import Metrics, benchmark, choose, percentile, recall_at_k
from cosine_search_demo import DOCS


class ANNBenchmarkTests(unittest.TestCase):

    def test_recall_counts_ids_not_positions(self):
        self.assertEqual(recall_at_k("ABE", "BEA", 3), 1)
        self.assertEqual(recall_at_k("ABE", "ABFE", 3), 2 / 3)
        self.assertEqual(recall_at_k("ABE", "AA", 3), 1 / 3)
        self.assertEqual(recall_at_k("ABE", "", 3), 0)

    def test_invalid_reference(self):
        for ids, k in [("AB", 3), ("AAB", 3), ("ABE", 0)]:
            with self.assertRaises(ValueError):
                recall_at_k(ids, "ABE", k)

    def test_nearest_rank(self):
        values = list(range(100, 0, -1))

        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile([8, 1, 4], 95), 8)

        with self.assertRaises(ValueError):
            percentile([], 99)

    def test_two_queries(self):
        centers = {"P1": [4, 3], "P2": [0, 1]}

        report = benchmark(
            DOCS,
            centers,
            [[1, 0], [3, 4]],
            [1, 2]
        )

        self.assertAlmostEqual(report[1].recall, 5 / 6)
        self.assertEqual(report[1].complete, 0.5)
        self.assertEqual(report[1].mean_docs, 3)

        self.assertEqual(report[2].recall, report[None].recall)
        self.assertEqual(report[2].complete, 1)
        self.assertEqual(report[2].mean_docs, 6)

    def test_choose_by_p95_after_filtering(self):
        report = {
            None: Metrics(1, 1, 100, 4, 6, 8),
            1: Metrics(0.8, 0.5, 30, 1, 2, 3),
            2: Metrics(0.95, 0.9, 60, 2, 4, 7),
        }

        self.assertEqual(choose(report, 0.95), 2)
        self.assertIsNone(choose(report, 1.0))


if __name__ == "__main__":
    unittest.main()