"""Offline batch checks with no API key or network requests."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from llm.embedding_client import EmbeddingClient


def row(i, vector):
    return SimpleNamespace(
        index=i,
        embedding=vector
    )


def reply(*rows):
    return SimpleNamespace(data=list(rows))


class BatchTests(unittest.TestCase):

    def setUp(self):
        patcher = patch("llm.embedding_client.OpenAI")
        self.factory = patcher.start()
        self.addCleanup(patcher.stop)

        self.sdk = MagicMock()
        self.create = self.sdk.embeddings.create
        self.client = EmbeddingClient(client=self.sdk)

        # Toy vectors identify the paper.
        # These are not semantic scores.
        self.vectors = {
            c: [float(i), 0.0]
            for i, c in enumerate("ABCDE", 1)
        }

        def reversed_response(*, model, input, encoding_format):
            self.assertEqual(model, "text-embedding-3-small")
            self.assertEqual(encoding_format, "float")
            self.assertIsInstance(input, list)

            rows = [
                row(i, self.vectors[t])
                for i, t in enumerate(input)
            ]

            # Simulate an out-of-order API response.
            return reply(*reversed(rows))

        self.create.side_effect = reversed_response

    def test_5_papers_3_requests_and_reversed_responses(self):
        texts = list("ABCDE")

        result = self.client.embed_batch(
            texts,
            batch_size=2
        )

        sent = [
            call.kwargs["input"]
            for call in self.create.call_args_list
        ]

        self.assertEqual(
            sent,
            [["A", "B"], ["C", "D"], ["E"]]
        )

        self.assertEqual(
            result,
            [self.vectors[t] for t in texts]
        )

        self.factory.assert_not_called()

    def test_duplicate_texts_keep_their_positions(self):
        texts = list("ABAA")

        result = self.client.embed_batch(texts, 2)

        self.assertEqual(
            result,
            [self.vectors[t] for t in texts]
        )

        self.assertEqual(self.create.call_count, 2)

    def test_empty_list_makes_no_calls(self):
        self.assertEqual(
            self.client.embed_batch([]),
            []
        )

        self.create.assert_not_called()

    def test_singleton_still_returns_a_matrix(self):
        self.assertEqual(
            self.client.embed_batch(["E"]),
            [self.vectors["E"]]
        )

    def test_bad_input_is_rejected_before_any_request(self):
        cases = [
            ("ABC", TypeError),
            (["A", 0], TypeError),
            (["A", "B", "  "], ValueError)
        ]

        for texts, exc in cases:
            with self.subTest(texts=texts):
                with self.assertRaises(exc):
                    self.client.embed_batch(texts, 1)

        self.create.assert_not_called()

    def test_invalid_sizes_are_rejected(self):
        cases = [
            (0, ValueError),
            (-1, ValueError),
            (2049, ValueError),
            (True, TypeError),
            (1.5, TypeError)
        ]

        for size, exc in cases:
            with self.subTest(size=size):
                with self.assertRaises(exc):
                    self.client.embed_batch(["A"], size)

        self.create.assert_not_called()

    def test_missing_duplicate_and_invalid_rows(self):
        for response in [
            reply(row(0, [1.])),
            reply(row(0, [1.]), row(0, [2.])),
            reply(row(0, [1.]), row(2, [2.])),
            reply(row(-1, [1.]), row(1, [2.])),
            reply(row(0, []), row(1, [2.])),
            reply(row(0, [1.]), row(1, [2., 3.])),
        ]:
            self.create.side_effect = None
            self.create.return_value = response

            with self.subTest(response=response):
                with self.assertRaises(RuntimeError):
                    self.client.embed_batch(["A", "B"])

    def test_dimension_change_between_requests(self):
        self.create.side_effect = [
            reply(row(0, [1.])),
            reply(row(0, [2., 3.]))
        ]

        with self.assertRaises(RuntimeError):
            self.client.embed_batch(["A", "B"], 1)

    def test_later_error_stops_and_propagates(self):
        self.create.side_effect = [
            reply(row(0, [1.])),
            TimeoutError("simulated")
        ]

        with self.assertRaises(TimeoutError):
            self.client.embed_batch(["A", "B", "C"], 1)

        self.assertEqual(self.create.call_count, 2)

    def test_token_budget_may_split_earlier(self):
        # Use a tiny budget so the split is easy to see.
        with patch(
            "llm.embedding_client._MAX_REQUEST_TOKENS",
            3
        ):
            self.client.embed_batch(
                list("ABCDE"),
                batch_size=5
            )

        sent = [
            call.kwargs["input"]
            for call in self.create.call_args_list
        ]

        self.assertEqual(
            sent,
            [list("ABC"), list("DE")]
        )


if __name__ == "__main__":
    unittest.main()