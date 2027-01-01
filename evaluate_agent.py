import argparse
import json
import re
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
from unittest.mock import patch

import reliability_demo as lab
from agent import reliability
from evaluation.answer_metrics import ratio, score
from evaluation.retention_cases import CASES, QUESTION, Fact

PARTIAL = "Insufficient evidence for the rest of the question."
PATTERNS = {
    "snapshots": r"Backup storage keeps snapshots for (\d+) days\.",
    "conversations": r"The agent stores conversations\. It keeps them for (\d+) days\.",
}


def observe(inputs):
    if inputs.get("case") not in {"ok", "repeat", "empty", "error"}:
        raise ValueError("Offline cases only")
    if lab.QUESTION != QUESTION:
        raise ValueError("Question changed")
    chunks = {}
    build = reliability.build_context

    def capture(*args, **kwargs):
        ctx = build(*args, **kwargs)
        chunks.clear()
        chunks.update({i: hit.chunk for i, hit in ctx.sources.items()})
        if ctx.text != "\n\n".join(f"[{i}] {c.text}" for i, c in chunks.items()):
            raise ValueError("Context text and source map disagree")
        return ctx

    # Observe the real builder during one serial offline run.
    with patch.object(reliability, "build_context", capture):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            report = lab.demo(**inputs)
    return report, chunks


def fact(text, chunk):
    for subject, pattern in PATTERNS.items():
        if match := re.fullmatch(pattern, text):
            source = (chunk.doc_id, chunk.page, chunk.section)
            return Fact(subject, int(match[1]), source)
    raise ValueError(f"Unknown sentence: {text!r}")


def parse(text, chunks):
    if text in ("", "Insufficient evidence."):
        return (), text
    body, sep, footer = text.partition("\n\nSources:\n")
    lines = body.splitlines()
    notice = lines.pop() if lines[-1:] == [PARTIAL] else ""
    if not sep or not lines:
        raise ValueError("Missing claims or Sources")

    answer, used = [], {}
    for line in lines:
        match = re.fullmatch(r"(.+) \[([1-9]\d*)\]", line)
        if not match or int(match[2]) not in chunks:
            raise ValueError(f"Invalid reference: {line!r}")
        ref = int(match[2])
        c = chunks[ref]
        answer.append(fact(match[1], c))
        used[ref] = f"[{ref}] {c.doc_id}, p.{c.page}, {c.section}"
    if sorted(footer.splitlines()) != sorted(used.values()):
        raise ValueError("Sources do not match the cited passages")
    return tuple(answer), notice


def grade(r, chunks, expected):
    errors = {}
    actual = asdict(r)
    actual["sources"] = {i: asdict(c) for i, c in chunks.items()}
    actual["last_event"] = r.trace[-1] if r.trace else None
    for key in ("stop", "status", "calls", "last_event", "tokens"):
        want = getattr(expected, key)
        if want is not None and actual[key] != want:
            errors[key] = f"got {actual[key]!r}, expected {want!r}"

    metrics = None
    try:
        answer, notice = parse(r.text, chunks)
        actual["facts"] = [asdict(f) for f in answer]
        actual["notice"] = notice
        evidence = tuple(fact(c.text, c) for c in chunks.values())
        if len({f.source for f in evidence}) != len(evidence):
            raise ValueError("Ambiguous sources: need chunk IDs")
        m = score(answer, evidence, r.status, gold=CASES["ok"].expected.facts)
        metrics = asdict(m)
        if not expected.matches_facts(answer):
            errors["facts"] = f"got {answer}, expected {expected.facts}"
        if notice != expected.notice:
            errors["notice"] = f"got {notice!r}, expected {expected.notice!r}"
        if answer and m.citation_accuracy != 1:
            errors["citation"] = "Cited evidence does not support every claim"
    except ValueError as exc:
        errors["parse"] = str(exc)

    return dict(actual=actual, metrics=metrics, errors=errors, passed=not errors,
                stop_ok="stop" not in errors, status_ok="status" not in errors,
                facts_ok=errors.keys().isdisjoint({"facts", "notice", "citation", "parse"}),
                calls_ok="calls" not in errors)


def evaluate():
    rows = {}
    for name, case in CASES.items():
        try:
            report, chunks = observe(case.inputs)
            rows[name] = grade(report, chunks, case.expected)
        except Exception as exc:
            # One broken case must not hide the remaining results.
            rows[name] = dict(passed=False, errors={"run": repr(exc)}, metrics=None)
    passed = sum(r["passed"] for r in rows.values())
    success = sum(r["metrics"]["success"] for r in rows.values() if r["metrics"])
    n = len(rows)
    return dict(total=n, passed=passed, success=success, rows=rows,
                pass_rate=ratio(passed, n), task_success_rate=ratio(success, n))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = evaluate()
    n, p, s = result["total"], result["passed"], result["success"]
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        flags = ("stop_ok", "status_ok", "facts_ok", "calls_ok", "passed")
        print(f"{'case':15}", *flags, "|      P      R     F1  Faith   Cite Task")
        for name, row in result["rows"].items():
            m = row["metrics"] or {}
            values = [m.get(k) for k in ("precision", "recall", "f1",
                                         "faithfulness", "citation_accuracy")]
            checks = [str(row.get(k, "-")).ljust(len(k)) for k in flags]
            scores = ["     -" if v is None else f"{v:6.1%}" for v in values]
            print(f"{name:15}", *checks, "|", *scores, m.get("success", "-"))
            for key, reason in row["errors"].items():
                print(f"  {key}: {reason}")
        if n:
            print(f"Regression {p}/{n} ({p/n:.1%}) | Task success {s}/{n} ({s/n:.1%})")
    return int(not n or p != n)


if __name__ == "__main__":
    raise SystemExit(main())