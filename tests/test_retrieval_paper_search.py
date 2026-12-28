import json
import unittest
from unittest.mock import Mock

from paper_search_demo import BUILDERS, MEMORY, PLANNING, TITLES, DemoEncoder
from retrieval.evaluation import score
from retrieval.paper_search import PaperSearch
from tools.executor import ToolExecutor
from tools.research_registry import build_research_registry
from tools.vector_registry import build_vector_registry


class PaperSearchTests(unittest.TestCase):
    def test_switch_backends(self):
        for name, build in BUILDERS.items():
            with self.subTest(backend=name):
                search = PaperSearch(TITLES, DemoEncoder(), build)
                hits = search.retrieve(PLANNING, 3)
                ids = "ABF" if name == "ivf" else "ABE"
                self.assertEqual([h.doc_id for h in hits], list(ids))
                self.assertEqual([h.title for h in hits], [TITLES[i] for i in ids])
                self.assertAlmostEqual(hits[2].score, 0.8 if name == "ivf" else 0.936)

    def test_build_once(self):
        encoder = Mock(wraps=DemoEncoder())
        build = Mock(wraps=BUILDERS["exact"])
        search = PaperSearch(TITLES, encoder, build)
        self.assertEqual(search.search_papers(PLANNING, 1), [TITLES["A"]])
        self.assertEqual(search.search_papers(MEMORY, 1), [TITLES["F"]])
        encoder.embed_batch.assert_called_once_with(list(TITLES.values()))
        build.assert_called_once()
        self.assertEqual(encoder.embed.call_count, 2)

    def test_invalid_queries_do_not_call_encoder(self):
        encoder = Mock(wraps=DemoEncoder())
        search = PaperSearch(TITLES, encoder)
        for q, k in [(" ", 1), (MEMORY, 0), (MEMORY, True), (MEMORY, 21)]:
            with self.assertRaises(ValueError):
                search.retrieve(q, k)
        encoder.embed.assert_not_called()

    def test_missing_vectors(self):
        encoder = Mock()
        encoder.embed_batch.return_value = [[1, 0]]
        with self.assertRaises(ValueError):
            PaperSearch(TITLES, encoder)

    def test_limit_is_an_upper_bound(self):
        for name, size in [("exact", 6), ("ivf", 3), ("hnsw", 5)]:
            search = PaperSearch(TITLES, DemoEncoder(), BUILDERS[name])
            self.assertEqual(len(search.retrieve(PLANNING, 10)), size)

    def test_full_list_can_miss_relevant_papers(self):
        for build in BUILDERS.values():
            hits = PaperSearch(TITLES, DemoEncoder(), build).retrieve(MEMORY, 3)
            ids = [h.doc_id for h in hits]
            self.assertEqual(ids, ["F", "B", "A"])
            self.assertEqual(score(ids, {"B", "E"}, 3).recall, 0.5)

    def test_tool_contract(self):
        search = PaperSearch(TITLES, DemoEncoder(), BUILDERS["hnsw"])
        executor = ToolExecutor(build_vector_registry(search))
        args = json.dumps({"query": PLANNING, "limit": 3})
        item = executor.execute_call("search_papers", args, "call_1")
        self.assertEqual(item["call_id"], "call_1")
        self.assertEqual(json.loads(item["output"])["data"], [TITLES[i] for i in "ABE"])
        old = ToolExecutor(build_research_registry())
        self.assertEqual(old.execute("search_papers", args)["data"], [])
        self.assertTrue(executor.execute("get_paper_count", '{"topic":"RAG"}')["success"])
        bad = executor.execute("search_papers", '{"query":"x","limit":0}')
        self.assertEqual(bad["error"]["code"], "INVALID_ARGUMENTS")


if __name__ == "__main__":
    unittest.main()