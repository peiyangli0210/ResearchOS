import unittest
from dataclasses import replace

import tiktoken

from context_demo import candidates
from retrieval.chunk_search import ChunkHit
from retrieval.context_builder import build_context, evidence_budget


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hits = candidates()

    def test_window(self):
        args = dict(fixed=2048, reserve=2048, margin=256)
        self.assertEqual(evidence_budget(8192, **args), 3840)
        self.assertEqual(evidence_budget(8192, cap=3000, **args), 3000)
        with self.assertRaises(ValueError):
            evidence_budget(4096, **args)

    def test_exact_fit(self):
        ctx = build_context(self.hits, budget=28)
        self.assertEqual(ctx.tokens, 28)
        self.assertIn("90 days", ctx.sources[1].chunk.text)
        self.assertIn("30 days", ctx.sources[2].chunk.text)

    def test_skip_and_keep_numbering(self):
        ctx = build_context(self.hits, budget=27)
        self.assertEqual(ctx.tokens, 21)
        self.assertNotIn("30 days", ctx.text)
        self.assertIn("[2] The agent can search messages.", ctx.text)
        self.assertEqual(ctx.sources[2], self.hits[2])

    def test_metadata(self):
        ctx = build_context(self.hits, budget=28, inline_metadata=True)
        self.assertEqual((ctx.tokens, len(ctx.sources)), (23, 1))
        self.assertIn("backup-v1 | p.5 | Backups", ctx.text)

    def test_duplicate_and_distinct_sources(self):
        a, b, _ = self.hits
        copy = replace(a.chunk, chunk_id="copy")
        other = replace(copy, doc_id="other", chunk_id="other-copy")
        hits = [a, a, ChunkHit(copy, 0.4), b, ChunkHit(other, 0.3)]
        ctx = build_context(hits, budget=100)
        self.assertEqual(list(ctx.sources.values()), [a, b, hits[-1]])

    def test_empty_and_invalid(self):
        self.assertEqual(build_context([], budget=10).text, "")
        self.assertEqual(build_context(self.hits, budget=0).sources, {})
        for bad in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                build_context(self.hits, budget=bad)

    def test_count_final_string(self):
        enc = tiktoken.get_encoding("o200k_base")
        for inline in (False, True):
            for budget in range(81):
                ctx = build_context(self.hits, budget=budget, inline_metadata=inline)
                self.assertEqual(ctx.tokens, len(enc.encode_ordinary(ctx.text)))
                self.assertLessEqual(ctx.tokens, budget)


if __name__ == "__main__":
    unittest.main()