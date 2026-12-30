import argparse
import json
import os

from evidence_demo import (
    CHUNKS,
    DOC_ID,
    GOLD,
    QUESTION,
    TITLE,
    DemoEncoder,
)

from retrieval.chunk_search import ChunkSearch
from retrieval.paper_search import PaperSearch

from tools.evidence_tool import build_evidence_tool
from tools.executor import ToolExecutor
from tools.selection import select_action
from tools.vector_registry import build_vector_registry


def build_registry():

    encoder = DemoEncoder()

    registry = build_vector_registry(
        PaperSearch({DOC_ID: TITLE}, encoder)
    )

    registry.register(
        build_evidence_tool(
            ChunkSearch(CHUNKS, encoder)
        )
    )

    return registry


def replay(registry):

    # Run offline retrieval experiments.
    executor = ToolExecutor(registry)

    experiments = [
        ("search_papers", 2),
        ("search_research_evidence", 1),
        ("search_research_evidence", 2),
    ]

    for name, k in experiments:

        args = json.dumps({
            "query": QUESTION,
            "limit": k
        })

        result = executor.execute(name, args)

        if not result["success"]:
            raise RuntimeError(result["error"])

        ids = {
            r["chunk_id"]
            for r in result["data"]
            if isinstance(r, dict)
        }

        print(
            name,
            k,
            f"success={result['success']} "
            f"has_gold={bool(ids & GOLD)}"
        )


def main(argv=None):

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument("--schemas", action="store_true")
    mode.add_argument("--check-key", action="store_true")
    mode.add_argument("--live", metavar="QUESTION")

    args = parser.parse_args(argv)

    if args.check_key or args.live is not None:

        # Load environment variables before client initialization.
        from dotenv import load_dotenv

        load_dotenv()

        if not os.getenv("OPENAI_API_KEY", "").strip():
            raise SystemExit(
                "Set OPENAI_API_KEY in the shell or ResearchOS/.env"
            )

    if args.check_key:
        print("OPENAI_API_KEY found (not authenticated)")
        return

    registry = build_registry()

    if args.schemas:

        print(json.dumps(
            registry.get_schemas(),
            indent=2
        ))

    elif args.live is not None:

        from llm.client import LLMClient

        response, call = select_action(
            LLMClient(),
            registry,
            args.live
        )

        if call is None:
            print("NO_CALL", response.output_text)
        else:
            print(call.name, call.arguments)

    else:
        replay(registry)


if __name__ == "__main__":
    main()