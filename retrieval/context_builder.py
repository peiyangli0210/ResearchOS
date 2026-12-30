"""Pack ranked evidence without splitting a source passage."""

from collections.abc import Iterable
from dataclasses import dataclass

import tiktoken

from retrieval.chunk_search import ChunkHit


@dataclass(slots=True)
class Context:
    text: str
    tokens: int
    sources: dict[int, ChunkHit]


def evidence_budget(window: int, *, fixed: int, reserve: int,
                    margin: int = 0, cap: int | None = None) -> int:
    if cap is None:
        cap = window
    limits = (window, fixed, reserve, margin, cap)
    if any(type(n) is not int or n < 0 for n in limits) or window == 0:
        raise ValueError("Invalid token limits")
    remaining = window - fixed - reserve - margin
    if remaining < 0:
        raise ValueError("Request exceeds window before adding evidence")
    return min(remaining, cap)


def build_context(
    hits: Iterable[ChunkHit],
    *,
    budget: int,
    encoding: str = "o200k_base",
    inline_metadata: bool = False,
) -> Context:
    if type(budget) is not int or budget < 0:
        raise ValueError("Expected a nonnegative token budget")

    enc = tiktoken.get_encoding(encoding)
    sources: dict[int, ChunkHit] = {}
    seen_ids, seen_text = set(), set()
    text, used = "", 0

    # Respect the caller's ranking, including any reranking.
    for hit in hits:
        c = hit.chunk
        key = (c.doc_id, c.text)
        if c.chunk_id in seen_ids or key in seen_text:
            continue

        number = len(sources) + 1
        header = f"{c.doc_id} | p.{c.page} | {c.section}\n" if inline_metadata else ""
        block = f"[{number}] {header}{c.text}"
        trial = f"{text}\n\n{block}" if text else block

        # Count the exact rendered string, including labels and separators.
        cost = len(enc.encode_ordinary(trial))
        if cost > budget:
            continue

        text, used = trial, cost
        sources[number] = hit
        seen_ids.add(c.chunk_id)
        seen_text.add(key)

    return Context(text, used, sources)