"""Per-turn failure handling for the existing ChatAgent."""

from dataclasses import dataclass, replace
from functools import partial
from random import uniform
from time import sleep
from types import SimpleNamespace
from typing import Callable

from openai import APIError, APIStatusError

from agent.conversation import ChatAgent, Reply
from llm.embedding_retry import _retry_after, _retryable
from retrieval.chunk_search import ChunkHit, ChunkSearch
from session_memory import MemoryConflict, SessionKey


@dataclass
class CheckedSearch:
    index: ChunkSearch
    is_oov: Callable[[str], bool] | None = None
    min_score: float | None = None
    tried: bool = False
    searched: bool = False
    found: bool = False
    failure: str | None = None

    def retrieve(self, query: str, limit: int = 3) -> list[ChunkHit]:
        self.tried = True
        if self.is_oov and self.is_oov(query):
            return []

        self.searched = True
        try:
            hits = self.index.retrieve(query, limit=limit)
        except TimeoutError:
            self.failure = "dependency_timeout"
            raise
        except ConnectionError:
            self.failure = "dependency_unavailable"
            raise

        if self.min_score is not None:
            hits = [h for h in hits if h.score >= self.min_score]
        self.found = self.found or bool(hits)
        return hits

    def classify(self, status: str) -> str:
        # Accumulate evidence across all searches in this turn.
        if status == "tool_error" and self.failure:
            return self.failure
        if status == "insufficient" and self.tried and not self.found:
            return "no_match" if self.searched else "unknown_terms"
        return status


MESSAGES = {
    "unknown_terms": "No known terms. Try another phrase.",
    "no_match": "No passage passed retrieval.",
    "dependency_timeout": "Search timed out. Try again later.",
    "dependency_unavailable": "Search is unavailable. Try again later.",
    "api_error": "Model request failed.",
    "intent_error": "Could not interpret the request. Please rephrase.",
    "tool_error": "Tool execution failed.",
}


class IntentFailure(Exception):
    def __init__(self, status: str):
        super().__init__(status)
        self.status = status


def safe_chat(agent: ChatAgent, *, session_id: str, question: str,
              is_oov: Callable[[str], bool] | None = None,
              min_score: float | None = None, wait=sleep) -> Reply:
    key = SessionKey(user_id=agent.user_id, session_id=session_id)

    def reject(status, text):
        return Reply(status, text, None, agent.memory.load(key).version)

    if not isinstance(question, str) or not question.strip():
        return reject("invalid_input", "Enter a question.")
    if min_score is not None and not -1 <= min_score <= 1:
        raise ValueError("Expected a cosine threshold in [-1, 1]")

    search = CheckedSearch(agent.search, is_oov, min_score)
    retry_left = True

    def invoke(fn, *args, **kwargs):
        # One extra model call shared by extraction, planning and writing.
        nonlocal retry_left
        try:
            return fn(*args, **kwargs)
        except APIStatusError as exc:
            if not retry_left or exc.status_code != 503 or not _retryable(exc):
                raise
            delay = _retry_after(exc.response.headers)
            if delay is not None and delay > 1:
                raise
            retry_left = False
            wait(delay if delay is not None else uniform(0.05, 0.2))
        return fn(*args, **kwargs)

    def extract(text):
        # Intent extraction happens outside the planner's error handling.
        try:
            return invoke(agent.extract, text)
        except (APIError, TimeoutError, ConnectionError) as exc:
            raise IntentFailure("api_error") from exc
        except (ValueError, RuntimeError) as exc:
            raise IntentFailure("intent_error") from exc

    api = agent.client.responses
    client = SimpleNamespace(
        responses=SimpleNamespace(create=partial(invoke, api.create),
                                  parse=partial(invoke, api.parse)),
        embeddings=agent.client.embeddings,
    )
    turn = replace(agent, search=search, client=client, extract=extract)
    try:
        reply = turn.chat(session_id=session_id, question=question)
    except MemoryConflict:
        return reject("conflict", "Session changed. Confirm the question again.")
    except IntentFailure as exc:
        return reject(exc.status, MESSAGES[exc.status])

    status = search.classify(reply.status)
    return reply._replace(status=status, text=MESSAGES.get(status, reply.text))