import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from check_regression import compare, main, save, snapshot


class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = snapshot()

    def setUp(self):
        self.new = deepcopy(self.base)
        self.ok = self.new["rows"]["ok"]

    def test_round_trip_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            save(path, self.base)
            old = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(compare(old, snapshot()), [])
            with self.assertRaises(FileExistsError):
                save(path, self.new)

    def test_context_regression(self):
        new = snapshot("context")
        self.assertEqual((new["passed"], new["success"]), (5, 0))
        self.assertTrue(any("ok.recall" in s for s in compare(self.base, new)))

    def test_cost_only_regression(self):
        new = snapshot("tokens")
        self.assertEqual(new["passed"], 6)
        issues = compare(self.base, new)
        self.assertEqual({s.split()[0] for s in issues}, {"ok.tokens", "repeat.tokens"})

    def test_inclusive_limit(self):
        self.ok["actual"]["tokens"] = 1617
        self.assertEqual(compare(self.base, self.new), [])
        self.ok["actual"]["tokens"] += 1
        self.assertIn("ok.tokens", compare(self.base, self.new)[0])

    def test_quality_drop_in_percentage_points(self):
        self.ok["metrics"]["faithfulness"] = 0.94
        reasons = compare(self.base, self.new)
        self.assertIn("ok.faithfulness 100.0% -> 94.0% (-6.0 pp)", reasons)

    def test_missing_metric(self):
        self.ok["metrics"]["faithfulness"] = None
        self.assertIn("availability", compare(self.base, self.new)[0])

    def test_missing_case(self):
        self.new["rows"].pop("error")
        with self.assertRaises(ValueError):
            compare(self.base, self.new)

    def test_changed_question(self):
        self.new["suite"]["question"] = "Another question"
        with self.assertRaises(ValueError):
            compare(self.base, self.new)

    def test_failure_cannot_become_baseline(self):
        self.new["rows"]["ok"] = dict(passed=False, errors={"run": "failed"}, metrics=None)
        self.assertTrue(compare(self.base, self.new))
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            save(Path(tmp) / "bad.json", self.new)

    def test_cli_codes(self):
        with TemporaryDirectory() as tmp:
            args = ["--baseline", str(Path(tmp) / "v1.json")]
            self.assertEqual(main(args), 2)
            self.assertEqual(main(args + ["--init"]), 0)
            self.assertEqual(main(args), 0)
            self.assertEqual(main(args + ["--demo", "tokens"]), 1)


if __name__ == "__main__":
    unittest.main()