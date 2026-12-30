import argparse
import json
import os
from types import SimpleNamespace as Item
from unittest.mock import Mock

from agent. reliability import run
from chunk_retrieval_demo import BACKUP, CHAT, SOURCES, local_encoder
from context_demo import QUESTION
from rag_demo import sample_response
from retrieval.chunk_retrieval import build_retriever


def offline(queries):
    # Synthetic usage makes the budget tests deterministic.
    encoder = local_encoder()
    steps = iter(enumerate(queries, 1))

    def embed(*, input, **kwargs):
        batch = isinstance(input, list)
        vectors = encoder.embed_batch(input if batch else [input])
        rows = [Item(index=i, embedding=v) for i, v in enumerate(vectors)]
        return Item(data=rows, usage=Item(total_tokens=50 if batch else 10))

    def plan(**kwargs):
        i, query = next(steps, (0, None))
        reply = Item(status="completed", output=[], output_text="DONE",
                     usage=Item(total_tokens=300, output_tokens=40))
        if query:
            reply.output_text = ""
            reply.output = [Item(
                type="function_call", name="collect_evidence", call_id=f"c{i}",
                arguments=json.dumps({"query": query, "limit": 1}),
            )]
        return reply

    def write(**kwargs):
        reply = sample_response(**kwargs)
        reply.usage = Item(input_tokens=300, output_tokens=200, total_tokens=500,
                           output_tokens_details=Item(reasoning_tokens=0))
        return reply

    return Item(embeddings=Item(create=embed), responses=Item(create=plan, parse=write))


def demo(case="ok", **limits):
    def make_search(encoder):
        search = build_retriever(SOURCES, encoder, size=12)
        if case == "empty":
            search.retrieve = Mock(return_value=[])
        if case == "error":
            search.retrieve = Mock(side_effect=TimeoutError())
        return search

    if case == "live":
        from dotenv import load_dotenv
        load_dotenv()
        if not os.getenv("OPENAI_API_KEY", "").strip():
            raise SystemExit("Set OPENAI_API_KEY in ResearchOS/.env")
        from openai import OpenAI
        client = OpenAI(timeout=60, max_retries=0)
    else:
        queries = {"ok": [BACKUP, CHAT], "repeat": [BACKUP] * 8}
        client = offline(queries.get(case, [BACKUP]))
    return run(client, make_search, QUESTION, **limits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["ok", "repeat", "empty", "error"], default="ok")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-calls", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=20000)
    parser.add_argument("--max-points", type=int, default=40000)
    parser.add_argument("--max-tools", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    args = vars(parser.parse_args())
    live, case = args.pop("live"), args.pop("case")
    if live and case != "ok":
        parser.error("Fault injection is offline only")
    report = demo("live" if live else case, **args)
    print(" | ".join(report.trace))
    print(f"stop={report.stop} status={report.status}")
    print(f"calls={report.calls} tokens={report.tokens} points={report.points}")
    print(report.text or "(no answer)")