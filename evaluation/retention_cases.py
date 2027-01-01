from collections import Counter
from dataclasses import dataclass


QUESTION = (
    "How long does the agent keep conversations "
    "and how long does backup storage keep snapshots?"
)


@dataclass(frozen=True)
class Fact:
    subject: str
    days: int
    source: tuple[str, int, str]  # Document ID, page, section


CHAT = Fact("conversations", 30, ("agent-v1", 2, "Memory"))
BACKUP = Fact("snapshots", 90, ("backup-v1", 5, "Backups"))


@dataclass(frozen=True)
class Expected:
    stop: str
    status: str
    calls: int
    facts: tuple[Fact, ...] = ()
    notice: str = ""
    last_event: str | None = None
    tokens: int | None = None

    def matches_facts(self, observed: tuple[Fact, ...]) -> bool:
        # Ignore order, but detect missing, extra and duplicate facts.
        return Counter(observed) == Counter(self.facts)


@dataclass
class Case:
    inputs: dict[str, str | int]
    expected: Expected


CASES = {
    "ok": Case(
        {"case": "ok"},
        Expected("planner_done", "complete", 7, (BACKUP, CHAT)),
    ),
    "repeat": Case(
        {"case": "repeat"},
        Expected("no_progress", "partial", 6, (BACKUP,),
                 notice="Insufficient evidence for the rest of the question."),
    ),
    "empty": Case(
        {"case": "empty"},
        Expected("planner_done", "insufficient", 3,
                 notice="Insufficient evidence."),
    ),
    "error": Case(
        {"case": "error"},
        Expected("tool_error", "tool_error", 2, last_event="c1:EXECUTION_ERROR"),
    ),
    "max_calls=6": Case(
        {"case": "ok", "max_calls": 6},
        Expected("planner_done", "call_limit", 6, last_event="write:blocked"),
    ),
    "max_tokens=355": Case(
        {"case": "ok", "max_tokens": 355},
        Expected("token_limit", "token_limit", 3,
                 last_event="plan:blocked", tokens=360),
    ),
}


if __name__ == "__main__":
    print(QUESTION)
    for name, case in CASES.items():
        e = case.expected
        print(name, e.stop, e.status, e.calls, [f.subject for f in e.facts])