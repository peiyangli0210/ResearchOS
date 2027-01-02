import json
import unittest

import httpx2
from openai import InternalServerError, OpenAI
from pydantic import ValidationError

from agent.conversation_query import Intent, Plan, local_intent, model_extractor, rewrite
from chunking_demo import CountEncoder
from llm.client import LLMClient
from retrieval.chunk_retrieval import Section, build_retriever
from session_memory import SessionKey, SessionMemory
from tools.evidence_tool import build_evidence_tool
from tools.executor import ToolExecutor
from tools.registry import ToolRegistry


Q = "What about backups?"


class RewriteTest(unittest.TestCase):
    def setUp(self):
        self.mem = SessionMemory()
        self.key = SessionKey(user_id="alice", session_id="A")
        self.empty = self.mem.load(self.key)
        self.mem.record_turn(self.empty, "对话保留多久？", "30 days [1]",
                             aspect="retention")
        self.base = self.mem.load(self.key)

    def test_real_retrieval(self):
        docs = [
            Section("agent-v1", 2, "Policy", "Conversation retention is 30 days."),
            Section("backup-v1", 5, "Policy", "Backup retention is 90 days."),
            Section("schedule-v1", 1, "Jobs", "Backup frequency is daily."),
        ]
        encoder = CountEncoder(" ".join(d.text for d in docs))
        registry = ToolRegistry()
        registry.register(build_evidence_tool(build_retriever(docs, encoder)))
        executor = ToolExecutor(registry)
        key = SessionKey(user_id="alice", session_id="B")
        seen = []
        for question in [Q, "How long are conversations retained?", Q,
                         "How often are backups made?", Q]:
            base = self.mem.load(key)
            plan = rewrite(question, base, local_intent)
            if plan.action == "clarify":
                self.assertIsNone(plan.query)
                print(plan.action, plan.clarification)
                continue
            args = json.dumps({"query": plan.query, "limit": 1})
            result = executor.execute("search_research_evidence", args)
            self.assertTrue(result["success"], result["error"])
            hit = result["data"][0]
            print(plan.action, plan.query, "->", hit["doc_id"], hit["page"], hit["text"])
            seen.append((hit["doc_id"], hit["page"]))
            self.mem.record_turn(base, question, hit["text"], aspect=plan.aspect)
        self.assertEqual(seen, [("agent-v1", 2), ("backup-v1", 5),
                                ("schedule-v1", 1), ("schedule-v1", 1)])
        self.assertEqual(self.mem.load(key).version, 4)

    def test_isolation_and_read_only(self):
        expected = Plan("rewrite", "backup retention", "retention")
        for q in (Q, "那备份呢？"):
            self.assertEqual(rewrite(q, self.base, local_intent), expected)
        for user, sid in [("alice", "B"), ("bob", "A")]:
            other = self.mem.load(SessionKey(user_id=user, session_id=sid))
            plan = rewrite(Q, other, local_intent)
            self.assertEqual(plan.action, "clarify")
            self.assertIn("retention or frequency", plan.clarification)
        self.assertEqual(self.mem.load(self.key), self.base)

    def test_explicit_question_wins(self):
        plan = rewrite("备份多久一次？", self.base, local_intent)
        self.assertEqual(plan, Plan("direct", "backup frequency", "frequency"))
        self.assertEqual(rewrite("What is HNSW?", self.base, local_intent),
                         Plan("direct", "What is HNSW?", None))

    def test_research_topic(self):
        first = rewrite("IVF Recall@10", self.base, local_intent)
        base = self.mem.record_turn(self.base, "IVF Recall@10", "See table.",
                                    aspect=first.aspect)
        self.assertEqual(rewrite("What about HNSW?", base, local_intent).query,
                         "hnsw recall@10")
        self.assertEqual(rewrite(Q, base, local_intent).action, "clarify")

    def test_no_resurrection_of_old_focus(self):
        base = self.mem.record_turn(self.base, "What is HNSW?", "An index.", aspect=None)
        plan = rewrite("那备份呢？", base, local_intent)
        self.assertIsNone(plan.query)
        self.assertIn("哪类备份", plan.clarification)
        self.assertEqual(rewrite("那它呢？", base, local_intent).action, "clarify")

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            rewrite(" ", self.base, local_intent)
        with self.assertRaises(ValidationError):
            Intent(kind="follow_up", subject="backup", aspect="retention")
        with self.assertRaises(ValidationError):
            Intent(kind="direct", subject="backup", aspect="recall@10")

    def sdk(self, result, status=200):
        # Exercise the real SDK without sending network requests.
        def handle(request):
            self.body = json.loads(request.content)
            if status != 200:
                return httpx2.Response(status, json={"error": {"message": "offline"}})
            part = {"type": "output_text", "text": json.dumps(result), "annotations": []}
            msg = {"type": "message", "id": "msg_test", "role": "assistant",
                   "status": "completed", "content": [part]}
            return httpx2.Response(200, json={
                "id": "resp_test", "object": "response", "created_at": 1,
                "model": self.body["model"], "status": "completed",
                "output": [msg], "usage": None,
            })

        sdk = OpenAI(api_key="offline-test", base_url="https://offline.invalid/v1",
                     max_retries=0,
                     http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))
        self.addCleanup(sdk.close)
        return model_extractor(LLMClient(client=sdk))

    def test_sdk_schema_and_input(self):
        extract = self.sdk({"kind": "follow_up", "subject": "backup", "aspect": None})
        self.assertEqual(rewrite(Q, self.base, extract).query, "backup retention")
        self.assertTrue(self.body["text"]["format"]["strict"])
        self.assertEqual(self.body["input"][1:], [{"role": "user", "content": Q}])

    def test_preserve_constraints(self):
        extract = self.sdk({"kind": "direct", "subject": None, "aspect": None})
        q = "Compare IVF and HNSW at Recall@10 under 5 ms."
        self.assertEqual(rewrite(q, self.base, extract), Plan("direct", q, None))

    def test_wrong_but_well_formed(self):
        extract = self.sdk({"kind": "direct", "subject": "backup", "aspect": "retention"})
        with self.assertRaisesRegex(ValueError, "disagrees"):
            rewrite(Q, self.empty, extract)

    def test_error_is_not_clarification(self):
        with self.assertRaises(InternalServerError):
            rewrite(Q, self.base, self.sdk({}, 503))


if __name__ == "__main__":
    unittest.main()