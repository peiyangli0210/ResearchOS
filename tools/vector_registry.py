"""Make a separate registry while preserving the original tool schemas."""

from dataclasses import replace

from retrieval.paper_search import PaperSearch
from tools.registry import ToolRegistry
from tools.research_registry import build_research_registry


def build_vector_registry(search: PaperSearch) -> ToolRegistry:
    original = build_research_registry()
    registry = ToolRegistry()
    for name in original.list_tools():
        tool = original.get(name)
        if name == "search_papers":
            tool = replace(
                tool,
                description="Rank paper titles by cosine similarity. Matches may be unrelated.",
                handler=search.search_papers,
            )
        registry.register(tool)
    return registry