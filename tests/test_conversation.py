import json
import unittest
from dataclasses import replace
from unittest.mock import call, patch

import httpx2
from openai import OpenAI

from conversation_demo import DOCS, make_agent, writer
from llm.client import LLMClient
from session_memory import MemoryConflict, SessionKey, SessionMemory


class ConversationTest(unittest.TestCase):
    def setUp(self):
        self.memory = SessionMemory()
        self.key = SessionKey(user_id="alice", session_id="A")
        self.agent = make_agent("alice", self.memory)

    def ask(self, question, sid="A"):
        return self.agent.chat(session_id=sid, question=question)

    def test_fresh_retrieval_and_citations(self):
        search = self.agent.search
        with patch.object(search, "retrieve", wraps=search.retrieve) as fetch:
            first = self.ask("对话保留多久？")
            second = self.ask("What about backups?")
        self.assertEqual(fetch.call_args_list, [
            call("conversation retention", limit=1),
            call("backup retention", limit=1),
        ])
        self.assertIn("[1] agent-v1, p.2", first.text)
        self.assertIn("[1] backup-v1, p.5", second.text)
        self.assertIn("90 days", second.text)
        self.assertNotIn("30 days", second.text)
        self.assertEqual(second.version, 2)
        state = self.memory.load(self.key)
        self.assertEqual(state.messages[2].content, "What about backups?")
        raw = self.agent.client.responses.parse.call_args.kwargs["input"][-1]["content"]
        task = json.loads(json.loads(raw)["question"])
        self.assertEqual(task, {"original": "What about backups?",
                                "first_query": "backup retention"})

    def test_isolation_skips_planner(self):
        self.ask("对话保留多久？")
        before = self.agent.client.responses.create.call_count
        bob = replace(self.agent, user_id="bob")
        replies = [self.ask("那备份呢？", "B"),
                   bob.chat(session_id="A", question="那备份呢？")]
        for r in replies:
            self.assertEqual((r.status, r.version, r.query), ("clarify", 0, None))
        self.assertEqual(self.agent.client.responses.create.call_count, before)

    def test_topic_change(self):
        self.ask("对话保留多久？")
        self.ask("备份多久一次？")
        r = self.ask("那备份呢？")
        self.assertEqual(r.query, "backup frequency")
        self.assertIn("daily", r.text)

    def test_updated_source(self):
        self.ask("备份保留多久？")
        updated = replace(DOCS[1], doc_id="backup-v2", text="Backup retention is 60 days.")
        self.agent = make_agent("alice", self.memory, docs=[updated])
        r = self.ask("那备份呢？")
        self.assertIn("60 days", r.text)
        self.assertIn("backup-v2", r.text)
        self.assertNotIn("90 days", r.text)

    def test_no_evidence(self):
        self.agent = replace(self.agent, budget=0)
        self.assertEqual(self.ask("对话保留多久？").status, "insufficient")
        self.assertEqual(self.memory.load(self.key).version, 0)
        self.agent.client.responses.parse.assert_not_called()

    def test_partial_does_not_advance_version(self):
        def partial(**kwargs):
            result = writer(**kwargs)
            result.output_parsed.status = "partial"
            return result

        self.agent.client.responses.parse.side_effect = partial
        r = self.ask("对话保留多久？")
        self.assertEqual((r.status, r.version), ("partial", 0))
        self.assertEqual(self.memory.load(self.key).messages, ())

    def test_bad_reference(self):
        def bad(**kwargs):
            result = writer(**kwargs)
            result.output_parsed.claims[0].ref = 99
            return result

        self.agent.client.responses.parse.side_effect = bad
        self.assertEqual(self.ask("备份保留多久？").status, "withheld")
        self.assertEqual(self.memory.load(self.key).messages, ())

    def test_failed_tool_preserves_focus(self):
        self.ask("对话保留多久？")
        before = self.memory.load(self.key)
        with patch.object(self.agent.search, "retrieve", side_effect=TimeoutError):
            with self.assertLogs("tools.executor", level="ERROR"):
                r = self.ask("备份多久一次？")
        self.assertEqual(r.status, "tool_error")
        self.assertEqual(self.memory.load(self.key), before)
        self.assertIn("90 days", self.ask("那备份呢？").text)

    def test_conflict_during_generation(self):
        def concurrent(**kwargs):
            self.memory.remember(self.key, "frequency")
            return writer(**kwargs)

        self.agent.client.responses.parse.side_effect = concurrent
        with self.assertRaises(MemoryConflict):
            self.ask("备份保留多久？")
        state = self.memory.load(self.key)
        self.assertEqual((state.aspect, state.messages), ("frequency", ()))

    @patch("dotenv.load_dotenv")
    def test_live_adapter_with_mock_http(self, _load):
        stages = []

        def handle(request):
            body = json.loads(request.content)
            name = body.get("text", {}).get("format", {}).get("name", "planner")
            stages.append(name)
            if name == "planner" and len(stages) == 2:
                output = [{"type": "function_call", "call_id": "c1",
                           "name": "collect_evidence",
                           "arguments": json.dumps({"query": "backup retention", "limit": 1})}]
            else:
                text = "DONE"
                if name == "Intent":
                    text = json.dumps({"kind": "follow_up", "subject": "backup",
                                       "aspect": None})
                if name == "Draft":
                    data = json.loads(body["input"][-1]["content"])
                    quote = data["evidence"].removeprefix("[1] ")
                    text = json.dumps({"status": "complete", "claims": [
                        {"ref": 1, "quote": quote, "statement": quote}]})
                output = [{"type": "message", "id": "msg_1", "role": "assistant",
                           "status": "completed", "content": [
                               {"type": "output_text", "text": text, "annotations": []}]}]
            return httpx2.Response(200, json={
                "id": "resp_1", "object": "response", "created_at": 1,
                "status": "completed", "model": body["model"], "output": output,
                "usage": {"total_tokens": 2, "input_tokens": 1, "output_tokens": 1,
                          "output_tokens_details": {"reasoning_tokens": 0}},
            })

        http = httpx2.Client(transport=httpx2.MockTransport(handle))
        self.memory.remember(self.key, "retention")
        with OpenAI(api_key="offline-test", base_url="https://offline.invalid/v1",
                    http_client=http, max_retries=0) as sdk:
            with patch("conversation_demo.LLMClient", return_value=LLMClient(client=sdk)):
                agent = make_agent("alice", self.memory, live=True)
                r = agent.chat(session_id="A", question="What about backups?")
        self.assertEqual(stages, ["Intent", "planner", "planner", "Draft"])
        self.assertIn("90 days", r.text)
        self.assertEqual((r.status, r.version), ("complete", 2))


if __name__ == "__main__":
    unittest.main()