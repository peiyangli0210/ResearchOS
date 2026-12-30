import json

from evidence_demo import (
    CHUNKS,
    DOC_ID,
    QUESTION,
    TITLE,
    DemoEncoder,
)

from retrieval.chunk_search import ChunkSearch
from retrieval.paper_search import PaperSearch

from tools.evidence_tool import build_evidence_tool
from tools.executor import ToolExecutor
from tools.vector_registry import build_vector_registry


if __name__ == "__main__":

    encoder = DemoEncoder()

    # Build the existing paper search registry.
    registry = build_vector_registry(
        PaperSearch({DOC_ID: TITLE}, encoder)
    )

    # Register the new evidence tool.
    registry.register(
        build_evidence_tool(
            ChunkSearch(CHUNKS, encoder)
        )
    )

    # Simulate one model request.
    args = json.dumps({
        "query": QUESTION,
        "limit": 2
    })

    # Execute the actual retrieval tool.
    item = ToolExecutor(registry).execute_call(
        "search_research_evidence",
        args,
        "call_demo"
    )

    result = json.loads(item["output"])

    if not result["success"]:
        raise RuntimeError(result["error"])

    print(item["call_id"])

    for row in result["data"]:
        print(
            row["chunk_id"],
            f"p.{row['page']}",
            round(row["score"], 3)
        )

        print(row["text"])