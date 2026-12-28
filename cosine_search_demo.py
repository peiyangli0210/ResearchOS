"""Demonstrate exact cosine similarity retrieval."""

from argparse import ArgumentParser

from retrieval.evaluation import rank, score
from retrieval.exact_search import ExactCosineIndex


# Synthetic document embeddings
DOCS = {
    "A": [3, 4],
    "B": [4, 3],
    "C": [0, 1],
    "D": [-1, 0],
    "E": [7, 24],
    "F": [24, 7],
}

QUERY = [1, 0]

GOLD = {"B", "E"}


def main(k: int) -> None:

    # Observe how rankings change as documents arrive
    prefix = {}

    for doc_id, vector in DOCS.items():

        prefix[doc_id] = vector

        ranked = rank(QUERY, prefix)

        print(
            f"Through {doc_id} "
            f"({len(prefix)}/{len(DOCS)}): "
            f"{ranked[:k]}"
        )

    # Build the index
    index = ExactCosineIndex(DOCS)

    # Perform exact search
    hits = index.search(QUERY, k)

    ids = [
        hit.doc_id
        for hit in hits
    ]

    # Verify against the reference ranking
    assert ids == rank(QUERY, DOCS)[:k]

    # Evaluate retrieval quality
    row = score(ids, GOLD, k)

    print(f"\nFull scan, K={k}")

    for pos, hit in enumerate(hits, start=1):
        print(
            f"{pos}. {hit.doc_id} "
            f"{hit.score:.2f}"
        )

    print(
        f"Precision@{k}={row.precision:.3f} "
        f"Recall@{k}={row.recall:.3f} "
        f"RR@{k}={row.rr:.3f}"
    )


if __name__ == "__main__":

    parser = ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be positive")

    main(args.k)