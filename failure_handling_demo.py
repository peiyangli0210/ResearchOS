"""Run one offline failure scenario or the whole set."""

import argparse
import socket
from contextlib import redirect_stdout

import httpx2
from openai import APIStatusError

from agent.failure_handling import safe_chat
from chunking_demo import terms
from conversation_demo import DOCS, make_agent, writer
from session_memory import SessionKey, SessionMemory

VOCAB = frozenset(terms(" ".join(d.text for d in DOCS)))
KEY = SessionKey(user_id="alice", session_id="A")
QUESTIONS = {
    "ok": "备份保留多久？",
    "empty": "   ",
    "clarify": "那备份呢？",
    "oov": "IVF Recall@10",
    "no_match": "What is HNSW?",
    "weak": "What is HNSW?",
    "timeout": "备份保留多久？",
    "retry": "备份保留多久？",
    "outage": "备份保留多久？",
    "conflict": "那备份呢？",
}


def is_oov(query):
    # This predicate is specific to the demo's CountEncoder and documents.
    return VOCAB.isdisjoint(terms(query))


def silent_search(query, limit):
    # The peer stays connected but never sends data.
    reader, peer = socket.socketpair()
    with reader, peer:
        reader.settimeout(0.01)
        reader.recv(1)


def http_error(code=503, **headers):
    request = httpx2.Request("POST", "https://offline.invalid/v1/responses")
    response = httpx2.Response(code, request=request, headers=headers)
    return APIStatusError("Offline fixture", response=response, body=None)


def simulate(case):
    agent = make_agent(KEY.user_id, SessionMemory())
    write = agent.client.responses.parse
    if case == "timeout":
        agent.search.retrieve = silent_search
    if case == "conflict":
        agent.memory.remember(KEY, "retention")

    def injected_writer(**kwargs):
        if case == "outage" or (case == "retry" and write.call_count == 1):
            raise http_error()
        if case == "conflict" and write.call_count == 1:
            agent.memory.remember(KEY, "frequency")
        return writer(**kwargs)

    write.side_effect = injected_writer
    reply = safe_chat(agent, session_id=KEY.session_id, question=QUESTIONS[case],
                      is_oov=is_oov, min_score=0.55 if case == "no_match" else None)
    return agent, reply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["all", *QUESTIONS], default="all")
    case = parser.parse_args().case
    for name in QUESTIONS if case == "all" else [case]:
        with redirect_stdout(None):
            agent, reply = simulate(name)
        calls = agent.client.responses.parse.call_count
        print(f"{name:9} {reply.status:19} v{reply.version} writer={calls}")
        if case != "all":
            print(repr(QUESTIONS[name]), "->", reply.query)
            print(reply.text)


if __name__ == "__main__":
    main()