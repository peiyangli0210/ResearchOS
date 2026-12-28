"""Offline fixtures for the six-paper retrieval experiment."""

import json
from functools import partial

from cosine_search_demo import DOCS
from retrieval.paper_search import PaperSearch, exact, hnsw, ivf
from tools.executor import ToolExecutor
from tools.vector_registry import build_vector_registry

TITLES = {
    "A": "LLM Agent Planning",
    "B": "Agent Memory Management",
    "C": "RAG Evaluation",
    "D": "Multi-Agent Collaboration",
    "E": "Long-Term Dialogue Recall for Agents",
    "F": "GPU Memory Management",
}
MEMORY = "How can an agent remember earlier conversations?"
PLANNING = "Find papers about agent planning."
BUILDERS = {
    "exact": exact,
    "ivf": partial(ivf, center_ids=("B", "C"), nprobe=1),
    "hnsw": partial(hnsw, m=2, seed=580, ef_search=3),
}


class DemoEncoder:
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        vectors = {title: DOCS[i] for i, title in TITLES.items()}
        return [vectors[text] for text in texts]

    def embed(self, text: str) -> list[float]:
        return {MEMORY: [1, 0], PLANNING: [3, 4]}[text]


if __name__ == "__main__":
    for name, build in BUILDERS.items():
        search = PaperSearch(TITLES, DemoEncoder(), build)
        for question in (PLANNING, MEMORY):
            hits = search.retrieve(question, 3)
            print(name, question, [(h.doc_id, round(h.score, 3)) for h in hits])
        registry = build_vector_registry(search)
        args = json.dumps({"query": PLANNING, "limit": 3})
        print(ToolExecutor(registry).execute("search_papers", args))