import argparse
import json
import os
from types import SimpleNamespace as Item

from agent.evidence import answer
from chunk_retrieval_demo import BACKUP, CHAT, SOURCES
from context_demo import QUESTION
from rag_demo import make_rag


def plan(*, input, **kwargs):
    # Fix the three queries so only the evidence budget changes.
    queries = (QUESTION, CHAT, BACKUP)
    i = sum(isinstance(x, dict) and x.get("type") == "function_call_output"
            for x in input)
    if i == len(queries):
        return Item(status="completed", output=[], output_text="DONE")
    call = Item(type="function_call", name="collect_evidence",
                arguments=json.dumps({"query": queries[i], "limit": 2}),
                call_id=f"call_{i + 1}")
    return Item(status="completed", output=[call], output_text="")


def make_demo(live=False):
    if not live:
        rag = make_rag()
        rag.llm.client.responses.create.side_effect = plan
        return rag

    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise SystemExit("Set OPENAI_API_KEY in ResearchOS/.env")

    from llm.client import LLMClient
    from llm.embedding_client import EmbeddingClient
    from retrieval.chunk_retrieval import build_retriever
    from retrieval.rag_pipeline import RAG

    llm = LLMClient()
    encoder = EmbeddingClient(client=llm.client)
    return RAG(build_retriever(SOURCES, encoder, size=12), llm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=28)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("Expected a nonnegative budget")
    if args.budget == 0:
        print("Insufficient evidence.")
        return
    pool, ctx, text = answer(make_demo(args.live), QUESTION, budget=args.budget)
    for i, run in enumerate(pool.runs.values(), 1):
        print(f"Q{i}  {'  '.join(run)}")
    print(f"Hits={sum(map(len, pool.runs.values()))}  Unique={len(pool.chunks)}")
    print(f"Evidence={ctx.tokens}/{args.budget}")
    for ref, hit in ctx.sources.items():
        print(f"[{ref}] {hit.chunk.chunk_id}")
    print(text)


if __name__ == "__main__":
    main()