import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from agent.failure_handling import CheckedSearch, safe_chat
from conversation_demo import make_agent, planner
from failure_handling_demo import KEY, QUESTIONS, http_error, is_oov, simulate
from session_memory import SessionMemory
from tools.evidence_tool import build_evidence_tool
from tools.executor import ToolExecutor
from tools.registry import ToolRegistry


class FailureTest(unittest.TestCase):
    def setUp(self):
        self.agent = make_agent(KEY.user_id, SessionMemory())
        self.api = self.agent.client.responses
        self.wait = Mock()

    def ask(self, case="ok", **options):
        return safe_chat(self.agent, session_id=KEY.session_id, question=QUESTIONS[case],
                         is_oov=is_oov, wait=self.wait, **options)

    def test_invalid_and_clarify_skip_planning(self):
        self.assertEqual(self.ask("empty").status, "invalid_input")
        self.assertEqual(self.ask("clarify").status, "clarify")
        self.api.create.assert_not_called()

    def test_intent_failures(self):
        for error, status in [(ValueError(), "intent_error"), (http_error(401), "api_error")]:
            self.agent = replace(self.agent, extract=Mock(side_effect=error))
            self.assertEqual(self.ask().status, status)
        self.api.create.assert_not_called()
        self.assertEqual(self.agent.memory.load(KEY).version, 0)

    def test_oov_tool_and_chat(self):
        registry = ToolRegistry()
        registry.register(build_evidence_tool(CheckedSearch(self.agent.search, is_oov)))
        args = json.dumps({"query": "qwertyunknownterm999", "limit": 1})
        with patch.object(self.agent.search, "retrieve") as fetch:
            result = ToolExecutor(registry).execute("search_research_evidence", args)
            self.assertEqual(result, {"success": True, "data": [], "error": None})
            self.assertEqual(self.ask("oov").status, "unknown_terms")
            fetch.assert_not_called()
        self.api.parse.assert_not_called()

    def test_same_question_two_outcomes(self):
        self.assertEqual(self.ask("weak", min_score=0.55).status, "no_match")
        self.api.parse.assert_not_called()
        self.assertEqual(self.ask("weak").status, "insufficient")
        self.api.parse.assert_called_once()
        self.assertEqual(self.agent.memory.load(KEY).version, 0)

    def test_empty_index_result(self):
        with patch.object(self.agent.search, "retrieve", return_value=[]):
            self.assertEqual(self.ask().status, "no_match")
        self.api.parse.assert_not_called()

    def test_no_search_is_not_no_match(self):
        self.agent = replace(self.agent, budget=0)
        self.assertEqual(self.ask().status, "insufficient")

    def test_later_oov_does_not_erase_hits(self):
        search = CheckedSearch(self.agent.search, is_oov)
        self.assertTrue(search.retrieve("backup"))
        self.assertEqual(search.retrieve("ivf"), [])
        self.assertEqual(search.classify("insufficient"), "insufficient")

    def test_socket_timeout(self):
        with self.assertLogs("tools.executor", level="ERROR"):
            agent, reply = simulate("timeout")
        self.assertEqual(reply.status, "dependency_timeout")
        agent.client.responses.parse.assert_not_called()
        self.assertEqual(agent.memory.load(KEY).messages, ())

    def test_failure_preserves_focus(self):
        self.ask()
        before = self.agent.memory.load(KEY)
        for error, status in [(ConnectionError(), "dependency_unavailable"),
                              (ValueError("bad index"), "tool_error")]:
            with patch.object(self.agent.search, "retrieve", side_effect=error):
                with self.assertLogs("tools.executor", level="ERROR"):
                    self.assertEqual(self.ask("weak").status, status)
            self.assertEqual(self.agent.memory.load(KEY), before)

    def test_writer_retry_once(self):
        agent, reply = simulate("retry")
        self.assertIn("[1] backup-v1, p.5", reply.text)
        self.assertEqual((reply.status, reply.version), ("complete", 1))
        self.assertEqual(agent.client.responses.parse.call_count, 2)
        self.assertEqual(agent.client.responses.create.call_count, 2)
        self.assertEqual(len(agent.memory.load(KEY).messages), 2)

    def test_persistent_503(self):
        self.api.parse.side_effect = http_error()
        self.assertEqual(self.ask().status, "api_error")
        self.assertEqual(self.api.parse.call_count, 2)
        self.wait.assert_called_once()
        self.assertEqual(self.agent.memory.load(KEY).version, 0)

    def test_shared_retry_budget(self):
        def flaky(**kwargs):
            if self.api.create.call_count == 1:
                raise http_error(**{"retry-after-ms": "50"})
            return planner(**kwargs)

        self.api.create.side_effect = flaky
        self.api.parse.side_effect = http_error()
        self.assertEqual(self.ask().status, "api_error")
        self.wait.assert_called_once_with(0.05)
        self.api.parse.assert_called_once()

    def test_do_not_retry(self):
        for error in [http_error(401), http_error(**{"retry-after": "5"}),
                      http_error(**{"x-should-retry": "false"})]:
            self.api.create.reset_mock()
            self.api.create.side_effect = error
            self.assertEqual(self.ask().status, "api_error")
            self.api.create.assert_called_once()
        self.wait.assert_not_called()

    def test_conflict_then_confirm(self):
        self.agent, reply = simulate("conflict")
        self.assertEqual((reply.status, reply.version, reply.query), ("conflict", 2, None))
        self.assertNotIn("90 days", reply.text)
        self.assertEqual(self.agent.memory.load(KEY).messages, ())
        fresh = self.ask("conflict")
        self.assertEqual((fresh.query, fresh.version), ("backup frequency", 3))
        self.assertIn("daily", fresh.text)


if __name__ == "__main__":
    unittest.main()