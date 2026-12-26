"""ResearchOS Day 4, Step 3: synchronous single-text and batched embeddings."""

from collections.abc import Iterator

from openai import OpenAI


_MAX_INPUTS = 2_048
_MAX_INPUT_TOKENS = 8_192
_MAX_REQUEST_TOKENS = 300_000


class EmbeddingClient:
    """Encode texts and preserve their input order across requests."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        client: OpenAI | None = None,
    ) -> None:
        self._model = model
        self._client = (
            client if client is not None
            else OpenAI(timeout=60.0, max_retries=0)
        )

    def embed(self, text: str) -> list[float]:
        """Keep the Step 2 single-string request and return one vector."""
        self._validate(text)
        return self._request(text)[0]

    def embed_batch(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[float]]:
        """Return one vector per text. Each text must fit the model's input limit."""
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")

        if not 1 <= batch_size <= _MAX_INPUTS:
            raise ValueError(f"batch_size must be between 1 and {_MAX_INPUTS}")

        # Validate the entire list before sending the first request.
        for text in texts:
            self._validate(text)

        vectors: list[list[float]] = []

        for batch in self._batches(texts, batch_size):
            rows = self._request(batch)

            if vectors and len(rows[0]) != len(vectors[0]):
                raise RuntimeError("Embedding dimension changed between batches")

            vectors.extend(rows)

        return vectors

    @staticmethod
    def _validate(text: str) -> None:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text.strip():
            raise ValueError("text cannot be blank")

    @staticmethod
    def _batches(
        texts: list[str],
        batch_size: int
    ) -> Iterator[list[str]]:
        """Group valid inputs by count and a conservative token budget."""

        batch: list[str] = []
        budget_used = 0

        for text in texts:
            # Byte-level BPE uses at most one token per UTF-8 byte.
            # This bound can overestimate tokens.
            # It is not a per-text length validator.
            # Overlong individual texts are left for the API to reject.
            bound = min(
                len(text.encode("utf-8")),
                _MAX_INPUT_TOKENS
            )

            if batch and (
                len(batch) == batch_size
                or budget_used + bound > _MAX_REQUEST_TOKENS
            ):
                yield batch
                batch = []
                budget_used = 0

            batch.append(text)
            budget_used += bound

        if batch:
            yield batch

    def _request(
        self,
        payload: str | list[str]
    ) -> list[list[float]]:
        """Reorder rows using the index local to this one request."""

        response = self._client.embeddings.create(
            model=self._model,
            input=payload,
            encoding_format="float"
        )

        expected = 1 if isinstance(payload, str) else len(payload)

        if len(response.data) != expected:
            raise RuntimeError("Unexpected embedding count")

        by_index: dict[int, list[float]] = {}

        for item in response.data:
            i = item.index

            if type(i) is not int or not 0 <= i < expected or i in by_index:
                raise RuntimeError("Invalid or duplicate embedding index")

            if not item.embedding:
                raise RuntimeError("Empty embedding")

            by_index[i] = item.embedding

        if len({len(v) for v in by_index.values()}) != 1:
            raise RuntimeError("Inconsistent embedding dimensions")

        return [by_index[i] for i in range(expected)]