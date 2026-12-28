import unittest
from functools import partial

from compare_ann import measure
from cosine_search_demo import DOCS
from retrieval.exact_search import ExactCosineIndex
from retrieval.hnsw_index import CosineHNSWIndex
from retrieval.ivf_index import CosineIVFIndex


class HNSWTests(unittest.TestCase):

    def setUp(self):
        self.index = CosineHNSWIndex(
            DOCS,
            m=2,
            seed=580
        )

        self.exact = ExactCosineIndex(DOCS)

    def test_trace_and_scores(self):
        result = self.index.search(
            [3, 4],
            k=3,
            ef_search=3
        )

        self.assertEqual(
            result.expanded,
            [
                ["F"],
                ["F", "B"],
                ["B", "A", "E"]
            ]
        )

        self.assertEqual(result.docs_scored, 5)

        self.assertEqual(
            result.hits,
            self.exact.search([3, 4], 3)
        )

    def test_graph_structure(self):
        base, middle, top = self.index.layers

        self.assertEqual(set(base), set(DOCS))
        self.assertEqual(set(middle), {"B", "F"})
        self.assertEqual(set(top), {"F"})

        for layer in self.index.layers:
            for u, neighbors in layer.items():
                self.assertNotIn(u, neighbors)

                self.assertLessEqual(
                    len(neighbors),
                    2
                )

                self.assertEqual(
                    len(set(neighbors)),
                    len(neighbors)
                )

                self.assertTrue(
                    set(neighbors) <= set(layer)
                )

    def test_wider_search_can_cross_a_lower_score(self):
        graph = {
            "B": ["F"],
            "F": ["A"],
            "A": []
        }

        scores = {
            "B": 0.96,
            "F": 0.8,
            "A": 1.0
        }

        for width, expected in [(1, "B"), (2, "A")]:
            best, _ = self.index._layer(
                graph,
                "B",
                width,
                lambda u: (-scores[u], u)
            )

            self.assertEqual(best[0][1], expected)

    def test_unreachable_document(self):
        self.assertTrue(
            all(
                "D" not in row
                for row in self.index.layers[0].values()
            )
        )

        self.assertEqual(
            self.exact.search([-1, 0], 1)[0].doc_id,
            "D"
        )

        result = self.index.search(
            [-1, 0],
            k=1,
            ef_search=6
        )

        self.assertEqual(
            result.hits[0].doc_id,
            "C"
        )

    def test_equal_scores(self):
        index = CosineHNSWIndex(
            {
                "B": [2, 0],
                "A": [1, 0]
            }
        )

        self.assertEqual(
            index.search([1, 0], k=1).hits[0].doc_id,
            "A"
        )

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            CosineHNSWIndex(DOCS, m=1)

        with self.assertRaises(ValueError):
            self.index.search(
                [1, 0],
                k=3,
                ef_search=2
            )

        for query in ([0, 0], [1, 2, 3]):
            with self.assertRaises(ValueError):
                self.index.search(query)

    def test_comparison(self):
        ivf = CosineIVFIndex(
            DOCS,
            {
                "P1": [4, 3],
                "P2": [0, 1]
            }
        )

        searches = {
            "Exact": None,
            "IVF": ivf.search,
            "HNSW": partial(
                self.index.search,
                ef_search=3
            )
        }

        rows = measure(
            DOCS,
            [[1, 0], [3, 4]],
            searches
        )

        self.assertEqual(
            rows["Exact"].recall,
            1
        )

        self.assertAlmostEqual(
            rows["IVF"].recall,
            5 / 6
        )

        self.assertEqual(
            rows["HNSW"].recall,
            1
        )

        self.assertEqual(
            rows["HNSW"].mean_docs,
            4.5
        )


if __name__ == "__main__":
    unittest.main()