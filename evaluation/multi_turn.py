"""Deterministic dialogue checks for the offline ResearchOS fixtures."""

from dataclasses import dataclass, replace
from unittest.mock import patch

from agent.conversation_query import local_intent
from agent.failure_handling import safe_chat
from chunking_demo import terms
from conversation_demo import DOCS, make_agent, writer
from evaluation.answer_metrics import ratio
from failure_handling_demo import KEY, http_error, silent_search
from session_memory import Message, SessionKey, SessionMemory


@dataclass(frozen=True)
class Turn:
    question: str
    target: str
    event: str = ""
    key: SessionKey = KEY


B = SessionKey(user_id="alice", session_id="B")
BOB = SessionKey(user_id="bob", session_id="A")
START = Turn("对话保留多久？", "chat")
ASK = "那备份呢？"
EN = "What about backups?"
FOLLOW = Turn(ASK, "old")
FREQ = "备份多久一次？"
HNSW = "What is HNSW?"
CASES = {
    "retention": (START, FOLLOW),
    "switch": (START, Turn(FREQ, "daily"), Turn(EN, "daily")),
    "session": (START, Turn(ASK, "clarify", key=B), FOLLOW),
    "user": (START, Turn(ASK, "clarify", key=BOB), FOLLOW),
    "abstain": (START, Turn(" ", "invalid_input"), Turn("IVF Recall@10", "unknown_terms"),
                Turn(HNSW, "no_match", "filter"), Turn(HNSW, "insufficient"), FOLLOW),
    "timeout": (START, Turn(FREQ, "dependency_timeout", "timeout"), FOLLOW),
    "outage": (START, Turn(FREQ, "api_error", "503"), FOLLOW),
    "conflict": (START, Turn(ASK, "conflict", "race"), Turn(ASK, "daily")),
    "refresh": (Turn("备份保留多久？", "old"), Turn(ASK, "fresh", "update")),
}
FAULTS = {"topic": "switch", "leak": "user", "pollute": "timeout", "stale": "refresh"}

# Hand-labeled expectations, independent of the retrieved documents.
ANSWERS = {
    "chat": ("conversation retention", "Conversation retention is 30 days.", "agent-v1, p.2, Memory"),
    "old": ("backup retention", "Backup retention is 90 days.", "backup-v1, p.5, Backups"),
    "daily": ("backup frequency", "Backup frequency is daily.", "schedule-v1, p.1, Jobs"),
    "fresh": ("backup retention", "Backup retention is 60 days.", "backup-v2, p.5, Backups"),
}
# Expected query, user-facing response and writer attempts.
STOPS = {
    "clarify": (None, "你指的是哪类备份？想问保留多久，还是多久备份一次？", 0),
    "invalid_input": (None, "Enter a question.", 0),
    "unknown_terms": ("ivf recall@10", "No known terms. Try another phrase.", 0),
    "no_match": (HNSW, "No passage passed retrieval.", 0),
    "insufficient": (HNSW, "Insufficient evidence.", 1),
    "dependency_timeout": ("backup frequency", "Search timed out. Try again later.", 0),
    "api_error": ("backup frequency", "Model request failed.", 2),
    "conflict": (None, "Session changed. Confirm the question again.", 1),
}


def snapshot(memory: SessionMemory):
    return {k: memory.load(k) for k in (KEY, B, BOB)}


def expectation(t: Turn, before: dict):
    base = before[t.key]
    # Predict the allowed state transition from the pre-turn snapshot.
    expected = before.copy()
    if t.target in ANSWERS:
        query, fact, source = ANSWERS[t.target]
        text = f"{fact} [1]\n\nSources:\n[1] {source}"
        status, attempts = "complete", 1
        pair = (Message(role="user", content=t.question), Message(role="assistant", content=text))
        expected[t.key] = base.model_copy(update=dict(
            version=base.version + 1, aspect=query.split()[-1], messages=base.messages + pair))
    else:
        status = t.target
        query, text, attempts = STOPS[status]
        if t.event == "race":
            expected[t.key] = base.model_copy(update=dict(version=base.version + 1, aspect="frequency"))

    # A conflict hides the old query in the reply, but the search already ran.
    wanted = [] if status in ("clarify", "invalid_input", "unknown_terms") else [query]
    if t.event == "race":
        wanted = ["backup retention"]
    return status, query, text, attempts, expected, wanted


def run_turn(memory: SessionMemory, t: Turn, inject: str) -> dict:
    before = snapshot(memory)
    status, query, text, attempts, expected, wanted = expectation(t, before)
    docs = DOCS
    if t.event == "update" and inject != "stale":
        latest = replace(DOCS[1], doc_id="backup-v2", text="Backup retention is 60 days.")
        docs = (DOCS[0], latest, DOCS[2])

    # Negative controls change the system under test, never the labels.
    user = "alice" if inject == "leak" else t.key.user_id
    agent = make_agent(user, memory, docs=docs)
    vocab = frozenset(word for d in docs for word in terms(d.text))
    if inject == "topic" and t.question == EN:
        agent = replace(agent, extract=lambda _: local_intent("备份保留多久？"))
    api = agent.client.responses

    def concurrent(**kwargs):
        memory.remember(t.key, "frequency")
        return writer(**kwargs)

    if t.event == "race":
        api.parse.side_effect = concurrent
    if t.event == "503":
        api.parse.side_effect = http_error()
    fetch = silent_search if t.event == "timeout" else agent.search.retrieve
    with patch.object(agent.search, "retrieve", wraps=fetch) as search:
        with patch.object(memory, "load", wraps=memory.load) as reads:
            r = safe_chat(agent, session_id=t.key.session_id, question=t.question,
                          is_oov=lambda q: vocab.isdisjoint(terms(q)),
                          min_score=0.55 if t.event == "filter" else None,
                          wait=lambda _: None)
    if inject == "pollute" and t.event == "timeout":
        base = before[t.key]
        memory.record_turn(base, t.question, r.text, aspect=base.aspect)
    after = snapshot(memory)

    actual = [call.args[0] for call in search.call_args_list]
    body, sep, footer = r.text.partition("\n\nSources:\n")
    gold, delimiter, citation = text.partition("\n\nSources:\n")
    checks = {
        "status": r.status == status,
        "query": r.query == query,
        "retrieval": actual == wanted,
        "answer": body == gold,
        "citation": (sep, footer) == (delimiter, citation),
        "writer": api.parse.call_count == attempts,
        "scope": reads.called and all(c.args[0] == t.key for c in reads.call_args_list),
        "memory": after == expected,
        "version": r.version == expected[t.key].version,
    }
    if status in ("clarify", "invalid_input"):
        checks["skip_planner"] = not api.create.called
    stale = None
    if t.event in ("race", "update"):
        stale = "90 days" in r.text or "backup-v1" in r.text
    return dict(
        target=t.target, status=r.status, query=r.query, searches=actual,
        version=after[t.key].version, reply_version=r.version, expected_version=expected[t.key].version,
        body=body, source=footer, writer=api.parse.call_count, stale=stale,
        follow=t.target in ANSWERS and t.question in (ASK, EN), isolation=t.key != KEY,
        errors=[k for k, ok in checks.items() if not ok],
    )


def evaluate(case="all", inject="none"):
    names = CASES if case == "all" else [case]
    if case != "all" and case not in CASES:
        raise ValueError("Unknown scenario")
    if inject != "none" and FAULTS.get(inject) not in names:
        raise ValueError("The selected scenario does not exercise this fault")
    rows, metrics = {}, {}

    def metric(name, flags):
        flags = list(flags)
        hits, total = sum(flags), len(flags)
        metrics[name] = dict(count=hits, total=total, rate=ratio(hits, total))

    for name in names:
        memory = SessionMemory()
        rows[name] = [run_turn(memory, t, inject) for t in CASES[name]]

    turns = [r for group in rows.values() for r in group]
    passed = {n: all(not r["errors"] for r in group) for n, group in rows.items()}
    metric("resolution", ("query" not in r["errors"] for r in turns if r["follow"]))
    metric("isolation", (not r["errors"] for r in turns if r["isolation"]))
    metric("contamination", ("memory" in r["errors"] for r in turns if r["target"] in STOPS))
    metric("recovery", (passed[n] for n in rows if n in ("timeout", "outage", "conflict")))
    metric("stale", (r["stale"] for r in turns if r["stale"] is not None))
    metric("task_success", passed.values())
    return dict(inject=inject, metrics=metrics, rows=rows, passed=all(passed.values()))