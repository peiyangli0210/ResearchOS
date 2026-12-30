import json
import os
import unittest
from unittest.mock import Mock, patch

from agent.evidence import EvidencePool, answer
from evidence_pool_demo import QUESTION, make_demo
from retrieval.chunk_search import Chunk, ChunkHit
from retrieval.rag_pipeline import INSUFFICIENT, WITHHELD, Claim, Draft, render


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rag = make_demo()
        self.api = self.rag.llm.client.responses

    def test_nine_hits_six_chunks(self):
        search = Mock()
        pool = EvidencePool(search)
        for q, ids in enumerate(("123", "245", "156")):
            search.retrieve.return_value = [
                ChunkHit(Chunk("doc", cid, 1, "Demo", cid), 0.5) for cid in ids
            ]
            pool.lookup(str(q), 3)
        self.assertEqual(len(pool.chunks), 6)
        self.assertEqual([h.chunk.chunk_id for h in pool.ranked()], list("125436"))

    def test_only_new_text_enters_history(self):
        pool, ctx, text = answer(self.rag, QUESTION, budget=28)
        history = self.api.create.call_args.kwargs["input"]
        batches = [json.loads(x["output"])["data"] for x in history
                   if isinstance(x, dict) and x.get("type") == "function_call_output"]
        self.assertEqual([len(b["new"]) for b in batches], [2, 1, 1])
        self.assertEqual(len(pool.chunks), 4)
        self.assertEqual(ctx.tokens, 28)
        self.assertAlmostEqual(ctx.sources[1].score, 2 / 61)
        self.assertAlmostEqual(ctx.sources[2].score, 1 / 62 + 1 / 61)
        self.assertIn("90 days. [1]", text)
        self.assertIn("30 days. [2]", text)

    def test_writer_only_sees_packed_evidence(self):
        _, ctx, text = answer(self.rag, QUESTION, budget=27)
        messages = self.api.parse.call_args.kwargs["input"]
        self.assertEqual(len(messages), 2)
        self.assertEqual(json.loads(messages[1]["content"]),
                         {"question": QUESTION, "evidence": ctx.text})
        self.assertEqual(ctx.tokens, 21)
        self.assertNotIn("30 days", ctx.text)
        self.assertIn("Insufficient evidence", text)

    def test_old_reference_is_rejected(self):
        _, large, _ = answer(self.rag, QUESTION, budget=28)
        _, small, _ = answer(self.rag, QUESTION, budget=27)
        quote = large.sources[2].chunk.text
        claim = Claim(statement=quote, quote=quote, ref=2)
        draft = Draft(status="complete", claims=[claim])
        self.assertEqual(render(draft, small), WITHHELD)

    def test_same_query_votes_once(self):
        pool = EvidencePool(self.rag.search)
        for limit in (1, 2, 2):
            pool.lookup(QUESTION, limit)
        self.assertEqual(len(pool.ranked()), 2)
        self.assertAlmostEqual(pool.ranked()[0].score, 1 / 61)

    def test_conflicting_id(self):
        search = Mock()
        pool = EvidencePool(search)
        search.retrieve.return_value = [
            ChunkHit(Chunk("d", "id", 1, "S", t), 0.7) for t in ("A", "B")
        ]
        with self.assertRaises(ValueError):
            pool.lookup("q", 2)
        self.assertFalse(pool.chunks)

    def test_empty_context_skips_writer(self):
        for budget in (0, 8):
            _, _, text = answer(self.rag, QUESTION, budget=budget)
            self.assertEqual(text, INSUFFICIENT)
        self.api.parse.assert_not_called()

    @patch.dict(os.environ, {}, clear=True)
    @patch("dotenv.load_dotenv")
    def test_missing_key(self, load):
        with self.assertRaisesRegex(SystemExit, "OPENAI_API_KEY"):
            make_demo(live=True)
        load.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()