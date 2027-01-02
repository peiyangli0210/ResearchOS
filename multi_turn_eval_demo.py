"""Replay offline dialogues. Exit 1 when any required check fails."""

import argparse
import json
from contextlib import redirect_stderr, redirect_stdout

from evaluation.multi_turn import CASES, FAULTS, evaluate


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--inject", choices=["none", *FAULTS], default="none")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.inject != "none" and args.case not in ("all", FAULTS[args.inject]):
        parser.error("Select all or the case that exercises this fault.")

    # Suppress fixture logs only during this serial offline demo.
    with redirect_stdout(None), redirect_stderr(None):
        report = evaluate(args.case, args.inject)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for name, rows in report["rows"].items():
            for i, row in enumerate(rows, 1):
                if args.case != "all" or row["errors"]:
                    print(f"{name}/{i} {row['status']} v{row['version']} {row['query']}")
                    print(row["body"])
                    if row["source"]:
                        print(row["source"])
                    if row["errors"]:
                        print("FAILED", ", ".join(row["errors"]))
        for name, m in report["metrics"].items():
            rate = "N/A" if m["rate"] is None else f"{m['rate']:.1%}"
            print(f"{name:15} {m['count']}/{m['total']}  {rate}")
        print("PASS" if report["passed"] else "FAIL")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())