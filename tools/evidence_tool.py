from dataclasses import asdict

from pydantic import BaseModel, ConfigDict, Field

from retrieval.chunk_search import ChunkSearch
from tools.definition import ToolDefinition


class EvidenceArgs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True
    )

    query: str = Field(
        min_length=1,
        description="Fact to look up."
    )

    limit: int = Field(
        ge=1,
        le=20,
        description="Maximum passages."
    )


def build_evidence_tool(search: ChunkSearch) -> ToolDefinition:

    # Reuse the index across calls.
    # Only query and limit come from the model.
    def search_research_evidence(
        query: str,
        limit: int
    ) -> list[dict]:

        hits = search.retrieve(query, limit=limit)

        # Preserve source IDs.
        # Assign citation numbers only in the final context.
        return [
            {
                **asdict(h.chunk),
                "score": h.score
            }
            for h in hits
        ]

    return ToolDefinition(
        name="search_research_evidence",

        description=(
            "Find source passages for facts and experiments. "
            "Check the text for support before citing it."
        ),

        args_schema=EvidenceArgs,

        handler=search_research_evidence,
    )