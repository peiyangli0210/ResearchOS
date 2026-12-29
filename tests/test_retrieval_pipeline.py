import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from chunk_retrieval_demo import BACKUP, CHAT, SOURCES, local_encoder
from retrieval.chunk_retrieval import Section, build_retriever


class PipelineTests(unittest.TestCase):
    def test_source_and_score(self):
        search = build_retriever(SOURCES, local_encoder(), size=12)
        hit = search.retrieve(CHAT, 1)[0]
        self.assertEqual(hit.chunk.chunk_id, "agent-v1#p2:c32-90")
        self.assertEqual(hit.chunk.text, SOURCES[0].text[32:90])
        self.assertAlmostEqual(hit.score, 3 / (30 ** 0.5))

    def test_backend_results(self):
        for name, probes in (("exact", 1), ("ivf", 2), ("hnsw", 1)):
            search = build_retriever(SOURCES, local_encoder(), size=12,
                                     backend=name, nprobe=probes)
            self.assertIn("30 days", search.retrieve(CHAT, 1)[0].chunk.text)
            self.assertIn("90 days", search.retrieve(BACKUP, 1)[0].chunk.text)

    def test_more_results_cannot_recover_an_unvisited_partition(self):
        search = build_retriever(SOURCES, local_encoder(), size=12,
                                 backend="ivf", nprobe=1)
        hits = search.retrieve(CHAT, 20)
        self.assertEqual(len(hits), 1)
        self.assertNotIn("30 days", hits[0].chunk.text)

    def test_build_once(self):
        encoder = Mock(wraps=local_encoder())
        search = build_retriever(SOURCES, encoder, size=12)
        search.retrieve(CHAT)
        search.retrieve(BACKUP)
        texts = [p for src in SOURCES for p in src.text.split("\n\n")]
        encoder.embed_batch.assert_called_once_with(texts)
        self.assertEqual(encoder.embed.call_count, 2)

    def test_bad_inputs(self):
        encoder = Mock()
        for options in ({"backend": "unknown"}, {"backend": "ivf", "nprobe": 3},
                        {"backend": "hnsw", "ef_search": 0}):
            with self.assertRaises(ValueError):
                build_retriever(SOURCES, encoder, **options)
        with self.assertRaises(ValueError):
            build_retriever([Section("a", 1, "Notes", " ")], encoder)
        encoder.embed_batch.assert_not_called()

    def test_client_restores_order(self):
        # Use the project client with a fake SDK and reversed response rows.
        with patch.dict("sys.modules", openai=SimpleNamespace(OpenAI=Mock)):
            from llm.embedding_client import EmbeddingClient

        local = local_encoder()

        def create(*, input, **kwargs):
            texts = [input] if isinstance(input, str) else input
            rows = [SimpleNamespace(index=i, embedding=local.embed(t))
                    for i, t in enumerate(texts)]
            return SimpleNamespace(data=rows[::-1])

        sdk = Mock()
        sdk.embeddings.create.side_effect = create
        search = build_retriever(SOURCES, EmbeddingClient(client=sdk), size=12)
        self.assertIn("30 days", search.retrieve(CHAT, 1)[0].chunk.text)
        self.assertIn("90 days", search.retrieve(BACKUP, 1)[0].chunk.text)
        self.assertEqual(sdk.embeddings.create.call_count, 3)


if __name__ == "__main__":
    unittest.main()