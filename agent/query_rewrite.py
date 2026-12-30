from dataclasses import replace

from pydantic import Field

from agent.core import Agent
from tools.evidence_tool import EvidenceArgs, build_evidence_tool
from tools.registry import ToolRegistry


class TopOneArgs(EvidenceArgs):
    limit: int = Field(ge=1, le=1)


def build_rewrite_agent(client, search, model="gpt-5.4-mini"):
    # Keep the existing tool and index. Only this experiment fixes k.
    registry = ToolRegistry()
    registry.register(replace(
        build_evidence_tool(search),
        args_schema=TopOneArgs,
        description=(
            "Search one passage from the original RAG paper (2005.11401v4). "
            "Use limit=1 and the exact user question first. "
            "Check which requested facts the text supports. If any are missing, "
            "search once more with a different query focused on those gaps. "
            "Preserve the topic and units. Never guess the missing values. "
            "Stop when supported or after two searches. Cite chunk_id and page "
            "for supported facts and state what remains unknown."
        ),
    ))
    return Agent(client, registry, model, max_iterations=3)