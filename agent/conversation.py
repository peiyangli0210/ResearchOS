import json
from dataclasses import dataclass
from typing import Callable, NamedTuple

from openai import OpenAI

from agent.conversation_query import Intent, rewrite
from agent.reliability import run
from retrieval.chunk_search import ChunkSearch
from session_memory import SessionKey, SessionMemory


class Reply(NamedTuple):
    status: str
    text: str
    query: str | None
    version: int


@dataclass(frozen=True)
class ChatAgent:
    # Bind the authenticated identity and its authorized index server-side.
    user_id: str
    memory: SessionMemory
    search: ChunkSearch
    client: OpenAI
    extract: Callable[[str], Intent]
    budget: int = 256

    def chat(self, *, session_id: str, question: str) -> Reply:
        key = SessionKey(user_id=self.user_id, session_id=session_id)
        base = self.memory.load(key)
        plan = rewrite(question, base, self.extract)

        if plan.action == "clarify":
            return Reply("clarify", plan.clarification or "", None, base.version)

        # Preserve both the original request and the resolved search intent.
        task = json.dumps(
            {"original": question, "first_query": plan.query},
            ensure_ascii=False,
        )
        # Reuse the index. run() creates a new evidence pool for this turn.
        report = run(self.client, lambda _: self.search, task, budget=self.budget)

        if report.status != "complete":
            return Reply(report.status, report.text, plan.query, base.version)

        # A stale snapshot raises MemoryConflict before the reply is returned.
        saved = self.memory.record_turn(
            base, question, report.text, aspect=plan.aspect
        )
        return Reply("complete", report.text, plan.query, saved.version)