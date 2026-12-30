import os
import unittest
from unittest.mock import Mock, patch

from agent.reliability import run
from reliability_demo import BACKUP, CHAT, QUESTION, SOURCES, build_retriever, demo, offline


def search(encoder):
    return build_retriever(SOURCES, encoder, size=12)


class ReliabilityTests(unittest.TestCase):
    def test_complete_and_accounting(self):
        r = demo()
        self.assertEqual((r.stop, r.status), ("planner_done", "complete"))
        self.assertEqual((r.calls, r.tokens, r.points), (7, 1470, 2430))
        self.assertIn("90 days", r.text)
        self.assertIn("30 days", r.text)

    def test_repeat_stops_and_keeps_evidence(self):
        r = demo("repeat")
        self.assertEqual((r.stop, r.status), ("no_progress", "partial"))
        self.assertEqual(r.trace.count("embed:10"), 1)
        self.assertIn("c3:+0", r.trace)
        self.assertIn("90 days", r.text)
        self.assertNotIn("30 days", r.text)

    def test_progress_resets_streak(self):
        sdk = offline([BACKUP, BACKUP, CHAT, CHAT])
        r = run(sdk, search, QUESTION, max_tools=5)
        self.assertEqual((r.stop, r.status), ("planner_done", "complete"))

    def test_different_queries_same_chunk(self):
        sdk = offline([BACKUP, "backup", "backup storage"])
        r = run(sdk, search, QUESTION)
        self.assertEqual(r.stop, "no_progress")
        self.assertEqual(r.trace.count("embed:10"), 3)

    def test_tool_limit_allows_writer(self):
        r = demo(max_tools=1)
        self.assertEqual((r.stop, r.status), ("tool_limit", "partial"))
        self.assertEqual(r.trace[-1], "write:500")

    def test_empty_and_failed_are_distinct(self):
        empty = demo("empty")
        with self.assertLogs("tools.executor", level="ERROR"):
            failed = demo("error")
        self.assertEqual(empty.status, "insufficient")
        self.assertEqual(failed.status, "tool_error")
        self.assertIn("c1:EXECUTION_ERROR", failed.trace)
        self.assertEqual(failed.text, "")
        for r in (empty, failed):
            self.assertNotIn("write:500", r.trace)

    def test_call_cap_includes_writer(self):
        sdk = offline([BACKUP, CHAT])
        sdk.responses.parse = Mock()
        r = run(sdk, search, QUESTION, max_calls=6)
        self.assertEqual((r.stop, r.status), ("planner_done", "call_limit"))
        self.assertEqual(r.calls, 6)
        self.assertEqual(r.trace[-1], "write:blocked")
        sdk.responses.parse.assert_not_called()

    def test_budget_inside_tool(self):
        with self.assertLogs("tools.executor", level="ERROR"):
            r = demo(max_calls=2)
        self.assertEqual((r.calls, r.status), (2, "call_limit"))

    def test_usage_thresholds(self):
        r = demo(max_tokens=355)
        self.assertEqual((r.tokens, r.status), (360, "token_limit"))
        r = demo(max_points=480)
        self.assertEqual((r.points, r.status), (480, "point_limit"))

    def test_api_timeout_counts_attempt(self):
        sdk = offline([])
        sdk.responses.create = Mock(side_effect=TimeoutError())
        r = run(sdk, search, QUESTION)
        self.assertEqual((r.calls, r.status), (2, "api_error"))

    def test_missing_usage(self):
        sdk = offline([])
        sdk.responses.create = Mock(return_value=Mock(usage=None))
        r = run(sdk, search, QUESTION)
        self.assertEqual(r.status, "usage_missing")

    def test_zero_and_invalid(self):
        self.assertEqual(demo(budget=0).calls, 0)
        with self.assertRaises(ValueError):
            demo(patience=0)

    @patch.dict(os.environ, {}, clear=True)
    @patch("dotenv.load_dotenv")
    def test_missing_key(self, load):
        with self.assertRaisesRegex(SystemExit, "OPENAI_API_KEY"):
            demo("live")
        load.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()