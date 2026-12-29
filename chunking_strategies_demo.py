"""Compare four strategies on one synthetic passage without network calls."""

from chunking_demo import CountEncoder

from retrieval.chunk_search import ChunkSearch

from retrieval.chunking_strategies import split_chunks


S = (
    "We ran three trials.",
    "The agent stores conversations.",
    "It keeps them for 30 days.",
    "GPU memory holds model weights.",
    "The cache uses 8 GB.",
)


TEXT = (
    " ".join(S[:3])
    + "\n\n"
    + " ".join(S[3:])
)


QUERY = "How long does the agent keep conversations?"


# Ground-truth evidence
GOLD = S[1] + " " + S[2]


# Fixed teaching vectors for sentence boundaries
VECTORS = dict(
    zip(
        S,
        [
            [3, 4],
            [1, 0],
            [4, 3],
            [0, 1],
            [7, 24],
        ],
        strict=True,
    )
)


MODES = (
    "fixed",
    "sentence",
    "recursive",
    "semantic",
)


def compare(
    mode,
    threshold=0.7,
):

    # Generate chunks using the selected strategy
    chunks = split_chunks(
        TEXT,
        doc_id="memory-v1",
        page=1,
        section="Results",
        size=12,
        strategy=mode,
        threshold=threshold,
        embed_batch=lambda texts: [
            VECTORS[t]
            for t in texts
        ],
    )

    # Use the same retrieval encoder for all strategies
    search = ChunkSearch(
        chunks,
        CountEncoder(TEXT),
    )

    # Retrieve the highest-ranked chunk
    hit = search.retrieve(
        QUERY,
        limit=1,
    )[0]

    return chunks, hit


if __name__ == "__main__":

    print(QUERY)

    for mode in MODES:

        chunks, hit = compare(mode)

        print(
            mode,
            [c.text for c in chunks],
        )

        print(
            "Top 1:",
            hit.chunk.text,
            round(hit.score, 3),
        )

        print(
            "Evidence in any chunk:",
            any(GOLD in c.text for c in chunks),
        )

        print(
            "Evidence in Top 1:",
            GOLD in hit.chunk.text,
        )