"""Offline tests. Run from the project root with the OpenAI SDK installed."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from llm.embedding_client import EmbeddingClient


class EmbeddingClientTests(unittest.TestCase):

    def setUp(self) -> None:
        # Prevent accidental real requests, even if injection regresses.
        patcher = patch("llm.embedding_client.OpenAI")
        self.factory = patcher.start()
        self.addCleanup(patcher.stop)

        self.sdk = MagicMock()
        self.create = self.sdk.embeddings.create

        self.row = SimpleNamespace(
            index=0,
            embedding=[0.6, 0.8]
        )

        self.create.return_value = SimpleNamespace(
            data=[self.row]
        )

        self.client = EmbeddingClient(client=self.sdk)

    def test_returns_vector_and_preserves_input(self):
        text = "  Agent Memory Management  "

        self.assertEqual(
            self.client.embed(text),
            [0.6, 0.8]
        )

        self.create.assert_called_once_with(
            model="text-embedding-3-small",
            input=text,
            encoding_format="float"
        )

        self.factory.assert_not_called()

    def test_custom_model(self):
        client = EmbeddingClient(
            model="test-model",
            client=self.sdk
        )

        client.embed("query")

        self.assertEqual(
            self.create.call_args.kwargs["model"],
            "test-model"
        )

    def test_blank_input_never_calls_api(self):
        for text in ("", "  ", "\t\n", "\u3000"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    self.client.embed(text)

        self.create.assert_not_called()

    def test_rejects_non_strings(self):
        for value in (None, 10, ["paper"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    self.client.embed(value)

        self.create.assert_not_called()

    def test_falsey_injected_client_is_used(self):
        self.sdk.__bool__.return_value = False

        client = EmbeddingClient(client=self.sdk)

        self.assertEqual(
            client.embed("query"),
            [0.6, 0.8]
        )

        self.factory.assert_not_called()

    def test_default_client_is_created_once_and_reused(self):
        create = self.factory.return_value.embeddings.create
        create.return_value = SimpleNamespace(data=[self.row])

        client = EmbeddingClient()

        client.embed("one")
        client.embed("two")

        self.factory.assert_called_once_with(
            timeout=60.0,
            max_retries=0
        )

        self.assertEqual(create.call_count, 2)

    def test_rejects_missing_result(self):
        self.create.return_value = SimpleNamespace(data=[])

        with self.assertRaises(RuntimeError):
            self.client.embed("query")

    def test_rejects_multiple_results(self):
        self.create.return_value = SimpleNamespace(
            data=[self.row, self.row]
        )

        with self.assertRaises(RuntimeError):
            self.client.embed("query")

    def test_rejects_empty_vector(self):
        self.row.embedding = []

        with self.assertRaises(RuntimeError):
            self.client.embed("query")

    def test_propagates_api_error(self):
        self.create.side_effect = TimeoutError(
            "simulated timeout"
        )

        with self.assertRaises(TimeoutError):
            self.client.embed("query")

        self.create.assert_called_once()


if __name__ == "__main__":
    unittest.main()