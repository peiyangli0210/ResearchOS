"""Compare evidence budgets using the local retriever."""

from argparse import ArgumentParser

from chunk_retrieval_demo import SOURCES, local_encoder
from retrieval.chunk_retrieval import build_retriever
from retrieval.context_builder import build_context

QUESTION = (
    "How long does the agent keep conversations "
    "and how long does backup storage keep snapshots?"
)


def candidates():
    search = build_retriever(SOURCES, local_encoder(), size=12)
    return search.retrieve(QUESTION, limit=3)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--budget", type=int, default=28)
    parser.add_argument("--inline", action="store_true")
    args = parser.parse_args()

    hits = candidates()
    print(QUESTION)
    for hit in hits:
        print(f"{hit.score:.3f}  {hit.chunk.chunk_id}")

    ctx = build_context(hits, budget=args.budget, inline_metadata=args.inline)
    print(f"\nEvidence tokens: {ctx.tokens}/{args.budget}")
    print(ctx.text or "(no evidence)")
    for number, hit in ctx.sources.items():
        print(f"[{number}] -> {hit.chunk.chunk_id}")