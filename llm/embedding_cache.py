"""Day 4 Step 4. Persistent cache-aside for the Step 3 embedding client."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openai import OpenAI


Vector = list[float]
BatchEncoder = Callable[[list[str], int], list[Vector]]


class CachedEmbeddingClient:
    """Cache a batch encoder's results in a local, file-backed SQLite database."""

    def __init__(
        self,
        *,
        path: str | Path,
        namespace: str,
        encode_batch: BatchEncoder,
    ) -> None:
        if not namespace.strip():
            raise ValueError(
                "Use a namespace identifying the embedding configuration"
            )

        self._path = Path(path)
        self._namespace = namespace
        self._encode = encode_batch

    @classmethod
    def from_openai(
        cls,
        *,
        path: str | Path,
        model: str = "text-embedding-3-small",
        revision: str = "v1",
        client: OpenAI | None = None,
    ) -> CachedEmbeddingClient:
        """Reuse Step 3. Bump revision when the encoder or preprocessing changes."""

        from llm.embedding_retry import RetryingEmbeddingClient

        backend = RetryingEmbeddingClient(
            model=model,
            client=client,
        )

        namespace = json.dumps(
            ["openai", model, "default-dimensions", revision]
        )

        return cls(
            path=path,
            namespace=namespace,
            encode_batch=backend.embed_batch,
        )

    def embed(self, text: str) -> Vector:
        """Share cache entries with the batch path."""

        return self.embed_batch([text])[0]

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[Vector]:
        """Compute only distinct misses and return one vector per original input."""

        if not isinstance(texts, list):
            raise TypeError("texts must be a list")

        if type(batch_size) is not int:
            raise TypeError("batch_size must be an integer")

        if not 1 <= batch_size <= 2048:
            raise ValueError("batch_size must be between 1 and 2048")

        if not texts:
            return []

        # Preserve the exact input. Use strip only to detect blank strings.
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Each text must be a string")

            if not text.strip():
                raise ValueError("Text cannot be blank")

        # Remove duplicates while preserving insertion order.
        unique = dict.fromkeys(texts)

        # Generate a deterministic cache key for each unique text.
        keys = {
            t: sha256(t.encode("utf-8")).hexdigest()
            for t in unique
        }

        # Create the database directory if necessary.
        self._path.parent.mkdir(parents=True, exist_ok=True)

        with closing(sqlite3.connect(self._path)) as db:

            # Initialize the cache table.
            db.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    namespace TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    PRIMARY KEY (namespace, digest)
                )
            """)

            # Retrieve existing embeddings.
            hits = self._read(db, list(keys.values()))

            # Collect only distinct cache misses.
            missing = [
                t for t in unique
                if keys[t] not in hits
            ]

            dimension = (
                len(next(iter(hits.values())))
                if hits else None
            )

            # Form requests after removing hits and duplicates.
            for start in range(0, len(missing), batch_size):
                batch = missing[start:start + batch_size]

                vectors = self._encode(batch, batch_size)

                if len(vectors) != len(batch):
                    raise ValueError(
                        "Expected one vector per missing text"
                    )

                rows = []

                for text, vector in zip(
                    batch, vectors, strict=True
                ):
                    self._check(vector)

                    if dimension is None:
                        dimension = len(vector)

                    if len(vector) != dimension:
                        raise ValueError(
                            "Inconsistent vector dimensions"
                        )

                    rows.append(
                        (
                            self._namespace,
                            keys[text],
                            json.dumps(vector),
                        )
                    )

                # Commit one successful batch at a time.
                # No API call holds a database write lock.
                with db:
                    db.executemany(
                        """
                        INSERT OR REPLACE INTO embeddings
                        VALUES (?, ?, ?)
                        """,
                        rows,
                    )

                # Merge newly computed vectors with cache hits.
                for text, vector in zip(
                    batch, vectors, strict=True
                ):
                    hits[keys[text]] = vector

        # Restore the original input order.
        # Copies prevent accidental mutation of repeated outputs.
        return [
            hits[keys[t]].copy()
            for t in texts
        ]

    def _read(
        self,
        db: sqlite3.Connection,
        digests: list[str],
    ) -> dict[str, Vector]:
        """Read multiple cache entries using parameterized SQL."""

        found: dict[str, Vector] = {}

        # Split large lookups into manageable SQL queries.
        for start in range(0, len(digests), 400):
            chunk = digests[start:start + 400]

            slots = ",".join("?" for _ in chunk)

            sql = (
                "SELECT digest, vector FROM embeddings "
                f"WHERE namespace = ? AND digest IN ({slots})"
            )

            for digest, encoded in db.execute(
                sql,
                (self._namespace, *chunk),
            ):
                vector = json.loads(encoded)

                self._check(vector)

                found[digest] = vector

        if len({len(v) for v in found.values()}) > 1:
            raise ValueError(
                "Inconsistent dimensions in the cached results"
            )

        return found

    @staticmethod
    def _check(vector: Vector) -> None:
        """Validate embedding values before storing or returning them."""

        if not isinstance(vector, list) or not vector or any(
            type(x) not in (float, int) or not isfinite(x)
            for x in vector
        ):
            raise ValueError(
                "Expected a non-empty, finite numeric vector"
            )