import argparse
import json
import os

from types import SimpleNamespace as Item

from agent.core import Agent

from evidence_demo import (
    CHUNKS,
    DOC_ID,
    QUESTION,
    TITLE,
)

from retrieval.chunk_search import ChunkSearch
from retrieval.paper_search import PaperSearch

from tool_selection_demo import build_registry

from tools.evidence_tool import build_evidence_tool
from tools.vector_registry import build_vector_registry


COUNT = "How many RAG papers are in the mock catalog?"


def replay_turn(*, input, **kwargs):
    """Simulate model decisions for offline experiments."""

    last = input[-1]

    # First model turn.
    if last.get("role") == "user":

        if last["content"] == COUNT:

            name = "get_paper_count"
            args = {"topic": "RAG"}
            cid = "call_count"

        elif last["content"] == QUESTION:

            name = "search_research_evidence"
            cid = "call_evidence"

            args = {
                "query": QUESTION,
                "limit": 2
            }

        else:
            raise ValueError(
                "Unknown offline example"
            )

        call = Item(
            type="function_call",
            name=name,
            arguments=json.dumps(args),
            call_id=cid
        )

        return Item(
            status="completed",
            output=[call],
            output_text=""
        )

    # Second model turn.
    # Build the reply from the actual tool output.
    result = json.loads(last["output"])

    if not result["success"]:
        raise RuntimeError(
            result["error"]["code"]
        )

    data = result["data"]

    if isinstance(data, int):

        text = (
            f"The mock catalog has {data} RAG papers."
        )

    else:

        text = next(
            (
                f"{r['text']} "
                f"[{r['chunk_id']}, p.{r['page']}]"
                for r in data
                if "disjoint" in r["text"]
            ),
            "Insufficient evidence."
        )

    return Item(
        status="completed",
        output=[],
        output_text=text
    )


def show_tool(call, result):
    """Display a concise tool execution trace."""

    body = json.loads(result["output"])

    value = (
        body["data"]
        if body["success"]
        else body["error"]["code"]
    )

    if (
        body["success"]
        and call.name == "search_research_evidence"
    ):

        value = [
            row["chunk_id"]
            for row in value
        ]

    print(
        f"{call.name} [{call.call_id}] -> {value}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        metavar="QUESTION"
    )

    args = parser.parse_args()

    if args.live is None:

        # Create a simulated model client.
        client = Item(
            responses=Item(
                create=replay_turn
            )
        )

        agent = Agent(
            client,
            build_registry(),
            max_iterations=3
        )

        questions = [COUNT, QUESTION]

    else:

        from dotenv import load_dotenv

        load_dotenv()

        if not os.getenv(
            "OPENAI_API_KEY", ""
        ).strip():

            raise SystemExit(
                "Set OPENAI_API_KEY in ResearchOS/.env"
            )

        from llm.client import LLMClient
        from llm.embedding_client import EmbeddingClient

        # Initialize the real model client.
        llm = LLMClient()

        # Use the same encoder for documents and queries.
        enc = EmbeddingClient(
            client=llm.client
        )

        registry = build_vector_registry(
            PaperSearch(
                {DOC_ID: TITLE},
                enc
            )
        )

        registry.register(
            build_evidence_tool(
                ChunkSearch(CHUNKS, enc)
            )
        )

        agent = Agent(
            llm.client,
            registry,
            llm.model,
            max_iterations=3
        )

        questions = [args.live]

    for question in questions:

        print(
            agent.run(
                question,
                on_tool=show_tool
            )
        )


if __name__ == "__main__":
    main()