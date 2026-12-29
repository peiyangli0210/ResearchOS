"""Day 6, Step 1. Real excerpts, fixed teaching vectors, no network."""

from retrieval.chunk_search import Chunk, ChunkSearch
from retrieval.evaluation import score
from retrieval.paper_search import PaperSearch


DOC_ID = "2005.11401v4"

TITLE = (
    "Retrieval-Augmented Generation for "
    "Knowledge-Intensive NLP Tasks"
)

QUESTION = (
    "How many words were in each Wikipedia chunk, "
    "and did chunks overlap?"
)

SOURCE = f"https://arxiv.org/pdf/{DOC_ID}"


# Short excerpts from Lewis et al.
# Whitespace has been normalized.
ABSTRACT = Chunk(
    doc_id=DOC_ID,
    chunk_id=f"{DOC_ID}#C1",
    page=1,
    section="Abstract",
    text="a dense vector index of Wikipedia",
)

SETUP = Chunk(
    doc_id=DOC_ID,
    chunk_id=f"{DOC_ID}#C2",
    page=4,
    section="3 Experiments",
    text=(
        "Each Wikipedia article is split into "
        "disjoint 100-word chunks"
    ),
)


CHUNKS = (ABSTRACT, SETUP)


# Human-labeled relevant evidence
GOLD = {SETUP.chunk_id}


class DemoEncoder:
    """Fixed teaching embeddings for offline experiments."""

    def embed(self, text: str) -> list[float]:

        vectors = {
            QUESTION: [1.0, 0.0],
            TITLE: [24.0, 7.0],
            ABSTRACT.text: [12.0, 5.0],
            SETUP.text: [4.0, 3.0],
        }

        return vectors[text]

    def embed_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return [
            self.embed(text)
            for text in texts
        ]


def main() -> None:

    encoder = DemoEncoder()

    # Build paper-level index
    papers = PaperSearch(
        {DOC_ID: TITLE},
        encoder,
    )

    # Build chunk-level index
    chunks = ChunkSearch(
        CHUNKS,
        encoder,
    )

    print(QUESTION)

    # Retrieve paper title
    paper = papers.retrieve(
        QUESTION,
        limit=1,
    )[0]

    print(
        f"Title  {paper.score:.3f}  "
        f"{paper.title}"
    )

    # Retrieve relevant chunks
    hits = chunks.retrieve(
        QUESTION,
        limit=2,
    )

    for hit in hits:

        chunk = hit.chunk

        print(
            f"{chunk.chunk_id}  "
            f"{hit.score:.3f}  "
            f"p.{chunk.page}  "
            f"{chunk.section}"
        )

        print(f"  {chunk.text}")
        print(f"  {SOURCE}#page={chunk.page}")

    # Evaluate evidence recall
    ranked = [
        hit.chunk.chunk_id
        for hit in hits
    ]

    for k in (1, 2):

        result = score(ranked, GOLD, k)

        print(
            f"Evidence Recall@{k} = "
            f"{result.recall:.0%}"
        )


if __name__ == "__main__":
    main()