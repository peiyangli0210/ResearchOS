"""Offline cache checks using a different SQLite database for each test."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from llm.embedding_cache import CachedEmbeddingClient


def encode(texts, batch_size):
    """Generate deterministic mock embeddings."""

    return [
        [float(ord(t[0])), float(len(t))]
        for t in texts
    ]


class CacheTests(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()

        self.addCleanup(tmp.cleanup)

        self.path = Path(tmp.name) / "cache.sqlite3"

        self.fetch = Mock(side_effect=encode)

        self.client = self.open()

    def open(self, namespace="toy:2:v1"):
        return CachedEmbeddingClient(
            path=self.path,
            namespace=namespace,
            encode_batch=self.fetch,
        )

    def test_cold_then_warm_across_instances(self):
        """Verify persistence across client instances."""

        a = self.client.embed("A")

        self.assertEqual(self.open().embed("A"), a)

        self.fetch.assert_called_once()

    def test_only_compute_distinct_misses_in_original_order(self):
        """Verify partial cache hits and deduplication."""

        self.client.embed_batch(["A", "B"])

        self.fetch.reset_mock()

        texts = ["A", "C", "A", "B", "C"]

        result = self.client.embed_batch(texts, 2)

        self.fetch.assert_called_once_with(["C"], 2)

        self.assertEqual(result, encode(texts, 2))

    def test_repeated_results_do_not_share_mutable_vectors(self):
        """Verify that duplicate outputs are independent."""

        result = self.client.embed_batch(["A", "A"])

        result[0][0] = 0.0

        self.assertEqual(result[1], [65.0, 1.0])

        self.assertEqual(
            self.client.embed("A"),
            [65.0, 1.0],
        )

    def test_key_includes_configuration(self):
        """Verify cache isolation across configurations."""

        for namespace in [
            "toy:2:v1",
            "other:2:v1",
            "toy:2:v2",
            "toy:3:v1",
        ]:
            self.open(namespace).embed("A")

        self.assertEqual(self.fetch.call_count, 4)

    def test_exact_input_and_case_are_preserved(self):
        """Verify exact text matching."""

        texts = ["A", "a", " A ", "A revised"]

        self.client.embed_batch(texts)

        self.fetch.assert_called_once_with(texts, 32)

    def test_validate_before_requesting(self):
        """Verify input validation before API calls."""

        self.assertEqual(
            self.client.embed_batch([]),
            [],
        )

        for bad, err in [
            ("A", TypeError),
            (["A", 1], TypeError),
            (["A", " "], ValueError),
        ]:
            with self.assertRaises(err):
                self.client.embed_batch(bad, 1)

        for bad in (False, 0, 2049):
            with self.assertRaises((TypeError, ValueError)):
                self.client.embed_batch(["A"], bad)

        self.fetch.assert_not_called()

    def test_batch_size_applies_after_filtering(self):
        """Verify batching after removing cache hits."""

        self.client.embed_batch(["A", "D"])

        self.fetch.reset_mock()

        self.client.embed_batch(list("ABCDEF"), 2)

        batches = [
            c.args[0]
            for c in self.fetch.call_args_list
        ]

        self.assertEqual(
            batches,
            [["B", "C"], ["E", "F"]],
        )

    def test_first_batch_survives_second_batch_failure(self):
        """Verify recovery after a partial failure."""

        self.fetch.side_effect = [
            encode(["A", "B"], 2),
            TimeoutError(),
        ]

        with self.assertRaises(TimeoutError):
            self.client.embed_batch(["A", "B", "C"], 2)

        self.fetch.reset_mock()

        self.fetch.side_effect = encode

        self.open().embed_batch(["A", "B", "C"], 2)

        self.fetch.assert_called_once_with(["C"], 2)

    def test_invalid_batch_is_not_cached(self):
        """Verify that malformed embeddings are rejected."""

        for rows in (
            [],
            [[1.0], []],
            [[1.0], [float("nan")]],
            [[1.0], [1.0, 2.0]],
        ):
            self.fetch.side_effect = [rows]

            with self.assertRaises(ValueError):
                self.client.embed_batch(["A", "B"])

        self.fetch.side_effect = encode

        self.client.embed_batch(["A", "B"])

        self.fetch.assert_called_with(["A", "B"], 32)

    def test_large_lookup_and_reordering(self):
        """Verify large cache lookups and output ordering."""

        texts = [str(i) for i in range(830)]

        self.client.embed_batch(texts)

        self.fetch.reset_mock()

        reverse = texts[::-1]

        self.assertEqual(
            self.open().embed_batch(reverse),
            encode(reverse, 32),
        )

        self.fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()