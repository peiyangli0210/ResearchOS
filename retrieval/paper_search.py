"""Build one index and expose a stable text search interface."""

from collections.abc import Callable, Mapping
from typing import NamedTuple, Protocol

from retrieval.exact_search import ExactCosineIndex, Hit, Vector
from retrieval.hnsw_index import CosineHNSWIndex
from retrieval.ivf_index import CosineIVFIndex

Docs = dict[str, Vector]
Search = Callable[[Vector, int], list[Hit]]


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...
    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class PaperHit(NamedTuple):
    doc_id: str
    title: str
    score: float


def exact(docs: Docs) -> Search:
    return ExactCosineIndex(docs).search_top_k


def ivf(docs: Docs, *, center_ids: tuple[str, ...], nprobe: int = 1) -> Search:
    if not set(center_ids) <= docs.keys():
        raise ValueError("Unknown center ID")
    centers = {i: docs[i] for i in center_ids}
    if type(nprobe) is not int or not 1 <= nprobe <= len(centers):
        raise ValueError("Invalid nprobe")
    index = CosineIVFIndex(docs, centers)
    return lambda q, k: index.search(q, k=k, nprobe=nprobe).hits


def hnsw(docs: Docs, *, ef_search: int = 32, m: int = 8,
         ef_construction: int = 40, seed: int = 42) -> Search:
    if type(ef_search) is not int or ef_search < 1:
        raise ValueError("Invalid ef_search")
    index = CosineHNSWIndex(docs, m, ef_construction, seed)
    # Use the configured width as a floor when the caller requests more hits.
    return lambda q, k: index.search(q, k=k, ef_search=max(k, ef_search)).hits


class PaperSearch:
    def __init__(self, titles: Mapping[str, str], encoder: Embedder,
                 build: Callable[[Docs], Search] = exact):
        self._titles = dict(titles)
        if not self._titles or any(not t.strip() for t in self._titles.values()):
            raise ValueError("Expected nonblank paper titles")
        self._encoder = encoder
        rows = encoder.embed_batch(list(self._titles.values()))
        docs: Docs = dict(zip(self._titles, rows, strict=True))
        self._search = build(docs)

    def retrieve(self, query: str, limit: int = 3) -> list[PaperHit]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Expected a nonblank query")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("Expected an integer limit from 1 to 20")
        hits = self._search(self._encoder.embed(query), limit)
        return [PaperHit(h.doc_id, self._titles[h.doc_id], h.score) for h in hits]

    def search_papers(self, query: str, limit: int) -> list[str]:
        return [h.title for h in self.retrieve(query, limit)]