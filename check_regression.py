import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

import reliability_demo as lab
from evaluate_agent import evaluate
from evaluation.retention_cases import CASES, QUESTION

BASE = Path(__file__).parent / "baselines" / "retention_v1.json"
QUALITY = ("precision", "recall", "f1", "faithfulness", "citation_accuracy")
TOKEN_LIMIT_PCT = 10


def experiment(mode):
    if mode == "context":
        return patch.object(lab, "run", partial(lab.run, budget=27))
    if mode == "tokens":
        original = lab.offline

        def heavier(queries):
            sdk = original(queries)
            write = sdk.responses.parse

            def wrapped(**kwargs):
                reply = write(**kwargs)
                # Simulate 200 extra input tokens per writer call.
                reply.usage.input_tokens += 200
                reply.usage.total_tokens += 200
                return reply

            sdk.responses.parse = wrapped
            return sdk

        return patch.object(lab, "offline", heavier)
    return nullcontext()


def snapshot(mode=None):
    with experiment(mode):
        report = evaluate()
    report["suite"] = {
        "scorer": "retention-v1", "question": QUESTION,
        "cases": {k: asdict(c) for k, c in CASES.items()},
        "documents": [asdict(s) for s in lab.SOURCES],
    }
    # Normalize tuples and integer keys before comparing with saved JSON.
    return json.loads(json.dumps(report, allow_nan=False))


def validate(report, *, baseline):
    rows = report["rows"]
    if not isinstance(rows, dict) or not rows or set(rows) != set(CASES):
        raise ValueError("Case set changed")
    if report["total"] != len(rows) or not report["suite"]:
        raise ValueError("Incomplete report")
    for name, row in rows.items():
        if row["passed"] is not True or row["errors"]:
            if baseline:
                raise ValueError(f"Failed baseline case: {name}")
            if row["metrics"] is None:
                continue
        tokens, m = row["actual"]["tokens"], row["metrics"]
        if type(tokens) is not int or tokens < 0 or not m or type(m["success"]) is not bool:
            raise ValueError(f"Invalid result: {name}")
        for key in QUALITY:
            v = m[key]
            if v is not None and (type(v) not in (int, float) or not 0 <= v <= 1):
                raise ValueError(f"Invalid {name}.{key}")


def compare(base, current):
    validate(base, baseline=True)
    validate(current, baseline=False)
    if base["suite"] != current["suite"]:
        raise ValueError("Different questions, cases, documents or scorer versions")

    failures = []
    for name, old in base["rows"].items():
        new = current["rows"][name]
        if new["passed"] is not True or new["errors"]:
            failures.append(f"{name} failed: {', '.join(new['errors'])}")
        a, b = old["metrics"], new["metrics"]
        if b is None:
            continue
        if a["success"] and not b["success"]:
            failures.append(f"{name} lost task success")
        for key in QUALITY:
            x, y = a[key], b[key]
            if x is None or y is None:
                if x != y:
                    failures.append(f"{name}.{key} availability changed")
            elif y < x:
                failures.append(f"{name}.{key} {x:.1%} -> {y:.1%} ({100*(y-x):+.1f} pp)")

        x, y = old["actual"]["tokens"], new["actual"]["tokens"]
        # Integer comparison keeps the exact threshold inclusive.
        if 100 * y > (100 + TOKEN_LIMIT_PCT) * x:
            delta = f"{(y-x)/x:+.1%}" if x else "from zero"
            failures.append(f"{name}.tokens {x} -> {y} ({delta})")
    return failures


def save(path, report):
    validate(report, baseline=True)
    data = json.dumps(report, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(data)


def summary(report):
    rows = report["rows"].values()
    n = len(rows)
    passed = sum(r["passed"] is True and not r["errors"] for r in rows)
    tasks = sum(r["metrics"]["success"] for r in rows if r["metrics"])
    counts = [r.get("actual", {}).get("tokens") for r in rows]
    total = sum(counts) if None not in counts else "N/A"
    return f"checks={passed}/{n} tasks={tasks}/{n} tokens={total}"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=BASE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init", action="store_true")
    mode.add_argument("--demo", choices=["context", "tokens"])
    args = parser.parse_args(argv)
    try:
        if args.init:
            save(args.baseline, snapshot())
            print("Saved", args.baseline)
            return 0
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        current = snapshot(args.demo)
        failures = compare(base, current)
        print("Base", summary(base))
        print("New ", summary(current))
        for reason in failures:
            print("-", reason)
        print("BLOCK" if failures else "PASS")
        return int(bool(failures))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print("ERROR", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())