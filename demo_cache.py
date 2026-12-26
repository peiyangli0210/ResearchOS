"""Offline, standard-library-only demonstration. No API key or network required."""

import argparse
import tempfile
from pathlib import Path

from llm.embedding_cache import CachedEmbeddingClient


class DemoEncoder:
    """Log each simulated request and emit small, deterministic toy vectors."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(
        self,
        texts: list[str],
        batch_size: int,
    ) -> list[list[float]]:
        assert len(texts) <= batch_size

        self.calls.append(texts.copy())

        return [
            [float(len(s)), float(sum(map(ord, s)))]
            for s in texts
        ]


def run(
    path: Path,
    texts: list[str],
    size: int,
) -> DemoEncoder:
    # Create a new client each run to demonstrate persistence.
    fake = DemoEncoder()

    client = CachedEmbeddingClient(
        path=path,
        namespace="toy:two-numbers:v1",
        encode_batch=fake.encode,
    )

    vectors = client.embed_batch(
        texts,
        batch_size=size,
    )

    assert len(vectors) == len(texts)

    print(
        f"inputs={len(texts):,}, "
        f"computed={sum(map(len, fake.calls)):,}, "
        f"requests={len(fake.calls):,}"
    )

    if len(texts) <= 10:
        print("  sent:", fake.calls)
        print("  returned:", list(zip(texts, vectors)))

    return fake


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--large",
        action="store_true",
        help="Simulate 100,000 titles",
    )

    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "embeddings.sqlite3"

        if args.large:
            # Simulate an initial corpus of 100,000 papers.
            papers = [
                f"Paper {i}"
                for i in range(100_000)
            ]

            first = run(path, papers, 32)

            # Update only 100 papers.
            for i in range(0, len(papers), 1000):
                papers[i] += " revised"

            second = run(path, papers, 32)

            assert len(first.calls) == 3125

            assert list(map(len, second.calls)) == [
                32, 32, 32, 4
            ]

        else:
            # Initial request.
            run(path, ["A", "B"], 2)

            # Partial cache hits and duplicate inputs.
            second = run(
                path,
                ["A", "C", "A", "B", "C"],
                2,
            )

            assert second.calls == [["C"]]

            # All inputs should now be cached.
            assert run(
                path,
                ["B", "A", "C"],
                2,
            ).calls == []


if __name__ == "__main__":
    main()