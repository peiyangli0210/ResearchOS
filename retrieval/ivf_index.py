"""Cosine IVF search with fixed centers and uncompressed vectors."""

from collections.abc import Mapping
from typing import NamedTuple

from retrieval.exact_search import (
    ExactCosineIndex,
    Hit,
    Vector,
    select_top_k,
)


class SearchResult(NamedTuple):
    hits: list[Hit]
    partitions: tuple[str, ...]
    docs_scored: int


class CosineIVFIndex:

    def __init__(
        self,
        docs: Mapping[str, Vector],
        centers: Mapping[str, Vector],
    ):

        if not centers:
            raise ValueError(
                "At least one center is required"
            )

        # Build an index for centroid search
        self._centers = ExactCosineIndex(centers)

        # Create an empty group for each centroid
        groups = {
            name: {}
            for name in centers
        }

        # Assign each document to its closest centroid
        for doc_id, vector in docs.items():

            best = self._centers.search_top_k(
                vector,
                k=1,
            )[0]

            groups[best.doc_id][doc_id] = vector

        # Build a separate index for each inverted list
        self._lists = {
            name: ExactCosineIndex(group)
            for name, group in groups.items()
        }

        # Store partition sizes for search statistics
        self._sizes = {
            name: len(group)
            for name, group in groups.items()
        }

    def search(
        self,
        query: Vector,
        k: int = 3,
        nprobe: int = 1,
    ) -> SearchResult:

        # Validate the number of partitions to search
        if (
            type(nprobe) is not int
            or not 1 <= nprobe <= len(self._lists)
        ):
            raise ValueError(
                "nprobe must be between 1 and "
                "the number of centers"
            )

        # Find the closest centroids
        nearest = self._centers.search_top_k(
            query,
            k=nprobe,
        )

        # Extract selected partition names
        names = tuple(
            hit.doc_id
            for hit in nearest
        )

        # Stream candidates from selected partitions
        candidates = (
            hit
            for name in names
            for hit in self._lists[name].iter_hits(query)
        )

        # Select global top-k across all candidates
        hits = select_top_k(
            candidates,
            k,
        )

        # Count the number of documents scored
        count = sum(
            self._sizes[name]
            for name in names
        )

        return SearchResult(
            hits,
            names,
            count,
        )