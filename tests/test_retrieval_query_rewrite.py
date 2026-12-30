import json
import os
import unittest
from unittest.mock import Mock, call, patch

from pydantic import ValidationError

from agent.query_rewrite import TopOneArgs
from evidence_demo import ABSTRACT, CHUNKS, QUESTION, SETUP
from query_rewrite_demo import RewriteEncoder, assess, live_agent, offline_agent

REWRITE = "RAG experiments Wikipedia chunk size in words and overlap policy"


class QueryRewriteTests(unittest.TestCase):
    def run_case(self, **kwargs):
        hits = []

        def record(request, result):
            row, = json.loads(result["output"])["data"]
            hits.append((request.call_id, row["chunk_id"]))

        answer = offline_agent(**kwargs).run(QUESTION, on_tool=record)
        return hits, answer

    def test_rewrite_and_reuse_index(self):
        encoder = Mock(wraps=RewriteEncoder())
        hits, answer = self.run_case(encoder=encoder)
        encoder.embed_batch.assert_called_once_with([c.text for c in CHUNKS])
        self.assertEqual(encoder.embed.call_args_list, [call(QUESTION), call(REWRITE)])
        self.assertEqual(hits, [("call_1", ABSTRACT.chunk_id), ("call_2", SETUP.chunk_id)])
        self.assertEqual(answer, f"{SETUP.text} [{SETUP.chunk_id}, p.4]")

    def test_repeat_is_insufficient(self):
        hits, answer = self.run_case(repeat=True)
        self.assertEqual([cid for _, cid in hits], [ABSTRACT.chunk_id] * 2)
        self.assertEqual(answer, "Insufficient evidence.")

    def test_stop_after_first_hit(self):
        encoder = Mock(wraps=RewriteEncoder())
        encoder.embed.return_value = [3.0, 4.0]
        hits, answer = self.run_case(encoder=encoder)
        self.assertEqual(hits, [("call_1", SETUP.chunk_id)])
        self.assertIn(SETUP.text, answer)

    def test_only_rewrite_missing_fact(self):
        row = {"text": "We use 80-word chunks", "chunk_id": "X", "page": 2}
        query, _ = assess([row])
        self.assertEqual(query, "RAG experiments Wikipedia overlap policy")

    def test_cannot_increase_limit(self):
        with self.assertRaises(ValidationError):
            TopOneArgs(query=QUESTION, limit=2)

    @patch.dict(os.environ, {}, clear=True)
    @patch("dotenv.load_dotenv")
    def test_missing_key(self, load):
        with self.assertRaisesRegex(SystemExit, "OPENAI_API_KEY"):
            live_agent()
        load.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()