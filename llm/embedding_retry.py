"""Bounded retries for a single ResearchOS embedding request."""

from collections.abc import Mapping
from email.utils import parsedate_to_datetime
from math import isfinite
from random import uniform
from time import monotonic, sleep, time

from openai import APIStatusError, OpenAI

from llm.embedding_client import EmbeddingClient


MAX_ATTEMPTS = 3

# Seconds to start another attempt, per HTTP request.
RETRY_WINDOW = 10.0


def _retryable(error: APIStatusError) -> bool:
    """Only replay known temporary failures."""

    if (
        error.response.headers
        .get("x-should-retry", "")
        .strip()
        .lower()
        == "false"
    ):
        return False

    if error.type == "insufficient_quota":
        return False

    if error.status_code == 429:
        return error.code in (
            "rate_limit_exceeded",
            "slow_down",
        )

    return error.status_code in (500, 503) and error.code in (
        None,
        "server_error",
        "server_is_overloaded",
        "slow_down",
    )


def _retry_after(
    headers: Mapping[str, str],
) -> float | None:
    """Read milliseconds first, then seconds or an HTTP date."""

    for key, scale in (
        ("retry-after-ms", 1000),
        ("retry-after", 1),
    ):
        value = headers.get(key)

        if not value:
            continue

        try:
            delay = float(value) / scale

        except ValueError:
            if key != "retry-after":
                continue

            try:
                delay = (
                    parsedate_to_datetime(value).timestamp()
                    - time()
                )

            except (
                ValueError,
                TypeError,
                OverflowError,
                OSError,
            ):
                continue

        if isfinite(delay) and delay > 0:
            return delay

    return None


class RetryingEmbeddingClient(EmbeddingClient):
    """Reuse Step 3 batching, validation and response ordering."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        client: OpenAI | None = None,
    ) -> None:

        # Step 3 already disables SDK retries
        # for its default client.
        if client is not None:
            client = client.with_options(max_retries=0)

        super().__init__(
            model=model,
            client=client,
        )

    def _request(
        self,
        payload: str | list[str],
    ) -> list[list[float]]:
        """Retry one payload and propagate uncertain outcomes."""

        deadline = monotonic() + RETRY_WINDOW

        attempt = 1

        while True:
            try:
                return super()._request(payload)

            except APIStatusError as error:

                # Stop when the error is permanent
                # or the attempt limit is reached.
                if (
                    attempt >= MAX_ATTEMPTS
                    or not _retryable(error)
                ):
                    raise

                # Respect server-provided retry delays.
                delay = _retry_after(
                    error.response.headers
                )

                # Fall back to exponential backoff
                # with full jitter.
                if delay is None:
                    delay = uniform(
                        0.0,
                        2 ** (attempt - 1),
                    )

                # Never shorten a server-directed wait
                # to fit our retry budget.
                if monotonic() + delay >= deadline:
                    raise

                sleep(delay)

                # Avoid retrying after an unexpected oversleep.
                if monotonic() >= deadline:
                    raise

                attempt += 1