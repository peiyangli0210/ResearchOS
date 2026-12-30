"""Use a local response fixture by default, or opt into live APIs."""

import json
import re
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import Mock

from chunk_retrieval_demo import CHAT, SOURCES, local_encoder
from context_demo import QUESTION
from llm.client import LLMClient
from retrieval.chunk_retrieval import build_retriever
from retrieval.rag_pipeline import Claim, Draft, RAG


def sample_response(*, input, **kwargs):
    # Only these two sample questions and single-line passages are supported.
    data = json.loads(input[1]["content"])
    question = data["question"]
    if question not in (CHAT, QUESTION):
        raise ValueError("The offline fixture only supports the two examples")
    needed = {CHAT: 1, QUESTION: 2}[question]
    claims = []
    for ref, quote in re.findall(r"^\[(\d+)\] (.+)$", data["evidence"], re.M):
        topics = ("conversations", "snapshots")
        if "days" in quote and any(t in question and t in quote for t in topics):
            claims.append(Claim(statement=quote, ref=int(ref), quote=quote))

    status = "complete" if len(claims) == needed else "partial"
    draft = Draft(status=status if claims else "insufficient", claims=claims)
    return SimpleNamespace(model="offline-fixture", status="completed",
                           output=[], usage=None, output_parsed=draft)


def make_rag(live=False):
    if live:
        from dotenv import load_dotenv
        from llm.embedding_client import EmbeddingClient

        load_dotenv()
        encoder, llm = EmbeddingClient(), LLMClient()
    else:
        sdk = Mock()
        sdk.responses.parse.side_effect = sample_response
        encoder, llm = local_encoder(), LLMClient(client=sdk)

    search = build_retriever(SOURCES, encoder, size=12)
    return RAG(search, llm)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--both", action="store_true")
    parser.add_argument("--budget", type=int, default=28)
    parser.add_argument("--live", action="store_true", help="Use paid APIs")
    args = parser.parse_args()

    rag = make_rag(args.live)
    question = QUESTION if args.both else CHAT
    print(question)
    print(rag.answer(question, budget=args.budget))