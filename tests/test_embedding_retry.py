"""Offline tests. No network requests, API keys or real sleep."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from openai import APIStatusError

from llm.embedding_retry import RetryingEmbeddingClient


class FakeError(APIStatusError):
    """Supply the fields used by the retry policy."""

    def __init__(self, status, code, **headers):
        Exception.__init__(self, code)

        self.status_code = status

        self.code = code

        self.type = None

        self.response = SimpleNamespace(
            headers=headers
        )


class RetryTests(unittest.TestCase):

    def setUp(self):
        sdk = Mock()

        self.client = RetryingEmbeddingClient(
            client=sdk
        )

        sdk.with_options.assert_called_once_with(
            max_retries=0
        )

        self.create = (
            sdk.with_options
            .return_value
            .embeddings
            .create
        )

        # Avoid actual waiting during unit tests.
        timer = patch("llm.embedding_retry.sleep")

        self.wait = timer.start()

        self.addCleanup(timer.stop)

    def test_retry_only_the_failed_batch(self):
        """Retry only the temporary failure."""

        def reply(*values):
            return SimpleNamespace(
                data=[
                    SimpleNamespace(
                        index=i,
                        embedding=[float(v)],
                    )
                    for i, v in enumerate(values)
                ]
            )

        self.create.side_effect = [
            reply(1, 2),
            FakeError(
                429,
                "rate_limit_exceeded",
                **{"retry-after": "2"},
            ),
            reply(3, 4),
            reply(5),
        ]

        result = self.client.embed_batch(
            list("ABCDE"),
            batch_size=2,
        )

        sent = [
            c.kwargs["input"]
            for c in self.create.call_args_list
        ]

        self.assertEqual(
            sent,
            [
                ["A", "B"],
                ["C", "D"],
                ["C", "D"],
                ["E"],
            ],
        )

        self.assertEqual(
            result,
            [[1.0], [2.0], [3.0], [4.0], [5.0]],
        )

        self.wait.assert_called_once_with(2.0)

    @patch(
        "llm.embedding_retry.uniform",
        side_effect=[0.3, 1.4],
    )
    def test_stop_after_three_attempts(self, jitter):
        """Verify maximum attempts and jitter."""

        error = FakeError(
            503,
            "server_is_overloaded",
        )

        self.create.side_effect = error

        with self.assertRaises(APIStatusError) as caught:
            self.client.embed("A")

        self.assertIs(caught.exception, error)

        self.assertEqual(self.create.call_count, 3)

        self.assertEqual(
            jitter.call_args_list,
            [call(0, 1), call(0, 2)],
        )

        self.assertEqual(
            self.wait.call_args_list,
            [call(0.3), call(1.4)],
        )

    def test_do_not_replay(self):
        """Verify permanent errors and uncertain outcomes."""

        for error in [
            FakeError(400, "invalid_input"),
            FakeError(401, "invalid_api_key"),
            FakeError(429, "credit_balance_exhausted"),
            FakeError(429, "insufficient_quota"),
            FakeError(429, "unknown"),
            FakeError(
                429,
                "slow_down",
                **{"x-should-retry": "false"},
            ),
            FakeError(
                503,
                "server_is_overloaded",
                **{"retry-after": "90"},
            ),
            TimeoutError("Unknown remote outcome"),
        ]:
            with self.subTest(error=error):
                self.create.reset_mock()

                self.create.side_effect = error

                with self.assertRaises(type(error)) as caught:
                    self.client.embed("A")

                self.assertIs(caught.exception, error)

                self.create.assert_called_once()

                self.wait.assert_not_called()


if __name__ == "__main__":
    unittest.main()