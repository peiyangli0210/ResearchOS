from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass

from evaluation.retention_cases import BACKUP, CASES, CHAT, Fact

Facts = tuple[Fact, ...]


@dataclass(frozen=True)
class Metrics:
    precision: float | None
    recall: float | None
    f1: float | None
    faithfulness: float | None
    citation_accuracy: float | None
    success: bool


def ratio(hits: int, total: int) -> float | None:
    return hits / total if total else None


def score(answer: Facts, evidence: Facts, status: str, *, gold: Facts) -> Metrics:
    def key(f: Fact):
        return f.subject, f.days

    # Match content once per gold occurrence, independently of citations.
    predicted = Counter(map(key, answer))
    target = Counter(map(key, gold))
    tp = (predicted & target).total()
    n, m = len(answer), len(gold)

    # Any supporting passage suffices for faithfulness.
    supported = set(map(key, evidence))
    sources = set(evidence)
    faithful = sum(key(f) in supported for f in answer)
    cited = sum(f in sources for f in answer)

    complete = status == "complete" and n > 0 and tp == n == m
    return Metrics(
        precision=ratio(tp, n),
        recall=ratio(tp, m),
        f1=ratio(2 * tp, n + m),
        faithfulness=ratio(faithful, n),
        citation_accuracy=ratio(cited, n),
        success=complete and cited == n,
    )


def task_success_rate(rows: Collection[Metrics]) -> float | None:
    return ratio(sum(row.success for row in rows), len(rows))


def sample_results() -> dict[str, Metrics]:
    # Manual labels from the offline runs: answer, packed evidence, status.
    both = (BACKUP, CHAT)
    runs = {
        "ok": (both, both, "complete"),
        "repeat": ((BACKUP,), (BACKUP,), "partial"),
        "empty": ((), (), "insufficient"),
        "error": ((), (), "tool_error"),
        "max_calls=6": ((), both, "call_limit"),
        "max_tokens=355": ((), (), "token_limit"),
    }
    gold = CASES["ok"].expected.facts
    return {name: score(*run, gold=gold) for name, run in runs.items()}


if __name__ == "__main__":
    rows = sample_results()
    for name, row in rows.items():
        print(name, row)
    print(f"Task success rate = {task_success_rate(rows.values()):.1%}")