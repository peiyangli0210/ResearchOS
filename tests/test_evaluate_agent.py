import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from unittest.mock import patch

from evaluate_agent import CASES, PARTIAL, evaluate, grade, main, observe


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r, cls.chunks = observe(CASES["ok"].inputs)
        cls.gold = CASES["ok"].expected

    def test_six_real_runs(self):
        result = evaluate()
        self.assertEqual((result["total"], result["passed"], result["success"]), (6, 6, 1))
        repeat = result["rows"]["repeat"]
        self.assertTrue(repeat["passed"])
        self.assertAlmostEqual(repeat["metrics"]["f1"], 2 / 3)
        self.assertFalse(repeat["metrics"]["success"])

    def test_relabeling_is_valid(self):
        r = replace(self.r, text=self.r.text.replace("[1]", "[7]"))
        chunks = dict(self.chunks)
        chunks[7] = chunks.pop(1)
        self.assertTrue(grade(r, chunks, self.gold)["passed"])

    def test_swapped_references(self):
        body, sep, footer = self.r.text.partition("\n\nSources:\n")
        body = body.replace("[1]", "[x]").replace("[2]", "[1]").replace("[x]", "[2]")
        r = replace(self.r, text=body + sep + footer)
        row = grade(r, self.chunks, self.gold)
        self.assertFalse(row["passed"])
        self.assertEqual(row["metrics"]["f1"], 1)
        self.assertEqual(row["metrics"]["citation_accuracy"], 0)

    def test_answer_and_evidence_are_independent(self):
        r = replace(self.r, text=self.r.text.replace("90 days", "60 days"))
        self.assertEqual(grade(r, self.chunks, self.gold)["metrics"]["f1"], 0.5)
        chunks = {i: replace(c, text=c.text.replace("90 days", "60 days"))
                  for i, c in self.chunks.items()}
        row = grade(self.r, chunks, self.gold)
        self.assertIn("citation", row["errors"])
        self.assertEqual(row["metrics"]["faithfulness"], 0.5)

    def test_bad_output_fails_closed(self):
        t = self.r.text
        for text in (t.replace("[1]", "[9]"), t.replace("p.5", "p.8"),
                     "Extra claim.\n" + t, t + "\n" + t.splitlines()[-1]):
            with self.subTest(text=text):
                row = grade(replace(self.r, text=text), self.chunks, self.gold)
                self.assertIn("parse", row["errors"])
                self.assertFalse(row["passed"])

    def test_missing_notice(self):
        case = CASES["repeat"]
        r, chunks = observe(case.inputs)
        r.text = r.text.replace("\n" + PARTIAL, "")
        self.assertIn("notice", grade(r, chunks, case.expected)["errors"])

    def test_empty_and_error_have_different_replies(self):
        for name, wrong in (("empty", ""), ("error", "Insufficient evidence.")):
            case = CASES[name]
            r, chunks = observe(case.inputs)
            row = grade(replace(r, text=wrong), chunks, case.expected)
            self.assertIn("notice", row["errors"])

    def test_budget_diagnostics(self):
        case = CASES["max_tokens=355"]
        r, chunks = observe(case.inputs)
        bad = replace(r, tokens=355, trace=[], calls=4, stop="x", status="y")
        row = grade(bad, chunks, case.expected)
        self.assertEqual(set(row["errors"]), {"tokens", "last_event", "calls", "stop", "status"})

    def test_failure_exit_and_continuation(self):
        with patch.dict(CASES["ok"].inputs, case="unknown"), redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["--json"]), 1)
        result = json.loads(out.getvalue())
        self.assertEqual(result["passed"], 5)
        self.assertIn("run", result["rows"]["ok"]["errors"])


if __name__ == "__main__":
    unittest.main()