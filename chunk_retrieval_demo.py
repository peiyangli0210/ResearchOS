"""Compare local indexes, or explicitly request live embeddings."""

from argparse import ArgumentParser

from chunking_demo import CountEncoder
from retrieval.chunk_retrieval import Section, build_retriever

SOURCES = (
    Section("agent-v1", 2, "Memory",
            "The agent can search messages.\n\n"
            "The agent stores conversations. It keeps them for 30 days."),
    Section("backup-v1", 5, "Backups",
            "Backup storage keeps snapshots for 90 days.\n\n"
            "Snapshots are encrypted at rest."),
)
CHAT = "How long does the agent keep conversations?"
BACKUP = "How long does backup storage keep snapshots?"
RUNS = (("exact", 1), ("ivf", 1), ("ivf", 2), ("hnsw", 1))


def local_encoder():
    return CountEncoder(" ".join(s.text for s in SOURCES))


def run(encoder, backend, nprobe=1):
    search = build_retriever(
        SOURCES, encoder, size=12, backend=backend, nprobe=nprobe,
    )
    print(backend, f"nprobe={nprobe}" if backend == "ivf" else "")
    for question in (CHAT, BACKUP):
        print(question)
        for hit in search.retrieve(question, limit=2):
            c = hit.chunk
            print(f"  {hit.score:.3f}  {c.chunk_id}  {c.section}  {c.text}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--live", action="store_true",
                        help="Send sample texts to the embedding API. May cost money.")
    args = parser.parse_args()

    if args.live:
        from dotenv import load_dotenv
        from llm.embedding_client import EmbeddingClient

        load_dotenv()
        run(EmbeddingClient(), "exact")
    else:
        encoder = local_encoder()
        for backend, probes in RUNS:
            run(encoder, backend, probes)