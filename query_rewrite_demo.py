import argparse
import json
import os
import re
from functools import partial
from types import SimpleNamespace as Item

from agent.query_rewrite import build_rewrite_agent
from evidence_demo import CHUNKS, QUESTION, DemoEncoder
from retrieval.chunk_search import ChunkSearch

PREFIX = "RAG experiments Wikipedia "
FACTS = {
    "chunk size in words": r"\b\d+-word chunks?\b",
    "overlap policy": r"\b(disjoint|non-overlapping)\b",
}


class RewriteEncoder(DemoEncoder):
    def embed(self, text):
        # Synthetic vectors for the offline exercise only.
        if text in {PREFIX + key for key in [*FACTS, " and ".join(FACTS)]}:
            return [3.0, 4.0]
        return super().embed(text)


def assess(rows):
    # Match only the phrasing in this exercise.
    missing, quotes = [], {}
    for fact, pattern in FACTS.items():
        for row in rows:
            if re.search(pattern, row["text"], re.I):
                cid = row["chunk_id"]
                quotes[cid] = f"{row['text']} [{cid}, p.{row['page']}]"
                break
        else:
            missing.append(fact)
    query = PREFIX + " and ".join(missing) if missing else None
    return query, list(quotes.values())


def replay_turn(*, input, repeat=False, **kwargs):
    outputs = [x for x in input if isinstance(x, dict)
               and x.get("type") == "function_call_output"]
    rows = []
    for item in outputs:
        body = json.loads(item["output"])
        if not body["success"]:
            raise RuntimeError(body["error"]["code"])
        rows.extend(body["data"])

    retry, quotes = assess(rows)
    if retry is None or len(outputs) >= 2:
        if retry:
            quotes.append("Insufficient evidence.")
        return Item(status="completed", output=[], output_text=" ".join(quotes))

    query = input[1]["content"] if not outputs or repeat else retry
    call = Item(type="function_call", name="search_research_evidence",
                arguments=json.dumps({"query": query, "limit": 1}),
                call_id=f"call_{len(outputs) + 1}")
    return Item(status="completed", output=[call], output_text="")


def offline_agent(repeat=False, encoder=None):
    create = partial(replay_turn, repeat=repeat)
    client = Item(responses=Item(create=create))
    search = ChunkSearch(CHUNKS, encoder or RewriteEncoder())
    return build_rewrite_agent(client, search)


def live_agent():
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise SystemExit("Set OPENAI_API_KEY in ResearchOS/.env")

    from llm.client import LLMClient
    from llm.embedding_client import EmbeddingClient

    llm = LLMClient()
    search = ChunkSearch(CHUNKS, EmbeddingClient(client=llm.client))
    return build_rewrite_agent(llm.client, search, llm.model)


def show_tool(call, result):
    body = json.loads(result["output"])
    if not body["success"]:
        print(call.call_id, body["error"]["code"])
        return
    print(f"{call.call_id}  {json.loads(call.arguments)['query']}")
    for row in body["data"]:
        print(f"  {row['chunk_id']}  {row['score']:.3f}  {row['text']}")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--repeat", action="store_true")
    mode.add_argument("--live", action="store_true")
    args = parser.parse_args()
    agent = live_agent() if args.live else offline_agent(args.repeat)
    print(agent.run(QUESTION, on_tool=show_tool))


if __name__ == "__main__":
    main()