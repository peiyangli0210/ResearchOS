"""Run multi-turn retrieval locally. Only --live uses paid model calls."""

import argparse
import json
import re
from contextlib import nullcontext, redirect_stdout
from types import SimpleNamespace as Item
from unittest.mock import Mock

from agent.conversation import ChatAgent
from agent.conversation_query import local_intent, model_extractor
from chunking_demo import CountEncoder, terms
from llm.client import LLMClient
from retrieval.chunk_retrieval import Section, build_retriever
from retrieval.rag_pipeline import Claim, Draft
from session_memory import SessionMemory


DOCS = (
    Section("agent-v1", 2, "Memory", "Conversation retention is 30 days."),
    Section("backup-v1", 5, "Backups", "Backup retention is 90 days."),
    Section("schedule-v1", 1, "Jobs", "Backup frequency is daily."),
)


def response(**fields):
    # No model tokens are consumed by the offline fixtures.
    usage = Item(input_tokens=0, output_tokens=0, total_tokens=0,
                 output_tokens_details=Item(reasoning_tokens=0))
    return Item(model="offline", status="completed", usage=usage, **fields)


def planner(*, input, **kwargs):
    if input[-1].get("type") == "function_call_output":
        return response(output=[], output_text="DONE")
    task = json.loads(input[-1]["content"].split("\n", 1)[1])
    call = Item(type="function_call", name="collect_evidence", call_id="c1",
                arguments=json.dumps({"query": task["first_query"], "limit": 1}))
    return response(output=[call], output_text="")


def writer(*, input, **kwargs):
    # Extract a quote from this turn's single-line sample passages.
    data = json.loads(input[-1]["content"])
    query = json.loads(data["question"])["first_query"]
    claims = []
    for ref, text in re.findall(r"^\[(\d+)\] (.+)$", data["evidence"], re.M):
        if set(terms(query)) <= set(terms(text)):
            claims.append(Claim(statement=text, quote=text, ref=int(ref)))
    status = "complete" if claims else "insufficient"
    return response(output=[], output_parsed=Draft(status=status, claims=claims))


def make_agent(user_id, memory, *, docs=DOCS, live=False):
    encoder = CountEncoder(" ".join(d.text for d in docs))
    index = build_retriever(docs, encoder)
    if live:
        from dotenv import load_dotenv
        load_dotenv()
        llm = LLMClient()
        client, extract = llm.client, model_extractor(llm)
    else:
        client = Mock()
        client.responses.create.side_effect = planner
        client.responses.parse.side_effect = writer
        extract = local_intent
    return ChatAgent(user_id, memory, index, client, extract)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Use paid model calls")
    parser.add_argument("--verbose", action="store_true", help="Show offline SDK logs")
    parser.add_argument("questions", nargs="*")
    args = parser.parse_args()
    agent = make_agent("alice", SessionMemory(), live=args.live)
    turns = [("A", q) for q in args.questions] or [
        ("A", "How long are conversations retained?"),
        ("A", "What about backups?"),
        ("B", "What about backups?"),
        ("A", "备份多久一次？"),
        ("A", "那备份呢？"),
    ]
    for sid, question in turns:
        print(f"\n{sid} > {question}")
        with nullcontext() if args.live or args.verbose else redirect_stdout(None):
            reply = agent.chat(session_id=sid, question=question)
        print(f"v{reply.version} | {reply.status} | {reply.query}")
        print(reply.text)


if __name__ == "__main__":
    main()