import json
import unittest

from chunking_demo import CountEncoder
from retrieval.chunk_retrieval import Section, build_retriever
from session_memory import SessionKey, SessionMemory
from tools.evidence_tool import build_evidence_tool
from tools.executor import ToolExecutor
from tools.registry import ToolRegistry


class SessionMemoryTest(unittest.TestCase):
    def setUp(self):
        docs = [
            Section("agent-v1", 2, "Policy", "Conversation retention is 30 days."),
            Section("backup-v1", 5, "Policy", "Backup retention is 90 days."),
            Section("schedule-v1", 1, "Jobs", "Backup frequency is daily."),
        ]
        encoder = CountEncoder(" ".join(d.text for d in docs))
        registry = ToolRegistry()
        registry.register(build_evidence_tool(build_retriever(docs, encoder)))
        self.executor = ToolExecutor(registry)
        self.memory = SessionMemory()
        self.a = SessionKey(user_id="alice", session_id="A")

    def top(self, query):
        args = json.dumps({"query": query, "limit": 1})
        result = self.executor.execute("search_research_evidence", args)
        self.assertTrue(result["success"], result["error"])
        hit = result["data"][0]
        print(f"{query} -> {hit['doc_id']} ({hit['score']:.4f})")
        return hit

    def test_same_session(self):
        self.assertIn("30 days", self.top("conversation retention")["text"])
        self.memory.remember(self.a, "retention")
        key = SessionKey(user_id="alice", session_id="A")
        query = self.memory.follow_up(key, "backup")
        self.assertEqual(query, "backup retention")
        hit = self.top(query)
        self.assertEqual((hit["doc_id"], hit["page"]), ("backup-v1", 5))
        self.assertIn("90 days", hit["text"])

    def test_new_session(self):
        self.memory.remember(self.a, "retention")
        b = SessionKey(user_id="alice", session_id="B")
        self.assertIsNone(self.memory.follow_up(b, "backup"))

    def test_other_user_same_session_id(self):
        self.memory.remember(self.a, "retention")
        bob = SessionKey(user_id="bob", session_id="A")
        self.assertIsNone(self.memory.follow_up(bob, "backup"))
        self.memory.remember(bob, "frequency")
        query = self.memory.follow_up(bob, "backup")
        self.assertIn("daily", self.top(query)["text"])
        self.assertEqual(self.memory.follow_up(self.a, "backup"), "backup retention")

    def test_raw_query_control(self):
        # Diagnostic only. A bare keyword can favor the wrong passage.
        self.assertEqual(self.top("backup")["doc_id"], "schedule-v1")
        self.assertIsNone(self.memory.follow_up(self.a, "backup"))
        self.memory.remember(self.a, "retention")
        self.assertIsNone(self.memory.follow_up(self.a, " "))


if __name__ == "__main__":
    unittest.main()