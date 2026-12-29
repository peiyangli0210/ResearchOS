"""Build a reusable chunk index from page sections."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial

from retrieval.chunk_search import ChunkSearch
from retrieval.chunking_strategies import split_chunks
from retrieval.paper_search import Embedder, exact, hnsw, ivf


@dataclass(frozen=True, slots=True)
class Section:
    doc_id: str
    page: int
    section: str
    text: str
    char_offset: int = 0


def build_retriever(
    sections: Iterable[Section],
    encoder: Embedder,
    *,
    size: int = 200,
    strategy: str = "recursive",
    threshold: float = 0.7,
    backend: str = "exact",
    nprobe: int = 1,
    ef_search: int = 32,
) -> ChunkSearch:
    if backend not in ("exact", "ivf", "hnsw"):
        raise ValueError("Unknown backend")
    if backend == "ivf" and (type(nprobe) is not int or nprobe < 1):
        raise ValueError("Invalid nprobe")
    if backend == "hnsw" and (type(ef_search) is not int or ef_search < 1):
        raise ValueError("Invalid ef_search")

    chunks, centers = [], []
    for src in sections:
        parts = split_chunks(
            src.text, doc_id=src.doc_id, page=src.page,
            section=src.section, char_offset=src.char_offset,
            size=size, strategy=strategy, threshold=threshold,
            embed_batch=encoder.embed_batch,
        )
        if parts:
            # Use the first chunk of each section as a teaching centroid.
            centers.append(parts[0].chunk_id)
            chunks.extend(parts)

    if not chunks:
        raise ValueError("No indexable text")

    build = exact
    if backend == "ivf":
        if nprobe > len(centers):
            raise ValueError("More probes than centers")
        build = partial(ivf, center_ids=tuple(centers), nprobe=nprobe)
    elif backend == "hnsw":
        build = partial(hnsw, ef_search=ef_search)

    # ChunkSearch embeds the final chunks and builds the index once.
    return ChunkSearch(chunks, encoder, build)