import unittest
from unittest.mock import create_autospec

from pydantic import ValidationError

from retrieval.chunk_search import Chunk, ChunkHit, ChunkSearch
from tools.evidence_tool import build_evidence_tool


class TestEvidenceTool(unittest.TestCase):

    def setUp(self):
        # Create a mock search engine before each test.
        self.search = create_autospec(ChunkSearch, instance=True)
        self.tool = build_evidence_tool(self.search)

    def test_tool_schema(self):
        """Verify the tool name, strict mode, and required parameters."""
        schema = self.tool.to_openai_schema()

        self.assertEqual(schema["name"], "search_research_evidence")
        self.assertTrue(schema["strict"])
        self.assertCountEqual(
            schema["parameters"]["required"],
            ["query", "limit"],
        )

    def test_returns_evidence_with_source_and_score(self):
        """Verify that the tool preserves evidence metadata and scores."""
        data = {
            "doc_id": "2005.11401v4",
            "chunk_id": "2005.11401v4#C2",
            "page": 4,
            "section": "3 Experiments",
            "text": "Each Wikipedia article is split into disjoint 100-word chunks",
        }

        # Mock the retrieval result.
        self.search.retrieve.return_value = [
            ChunkHit(Chunk(**data), 0.8)
        ]

        # Execute the tool handler.
        result = self.tool.handler(
            query="Wikipedia chunks",
            limit=2,
        )

        # Verify that the correct arguments are passed to the retriever.
        self.search.retrieve.assert_called_once_with(
            "Wikipedia chunks",
            limit=2,
        )

        # Verify that all metadata and the similarity score are preserved.
        self.assertEqual(result, [{**data, "score": 0.8}])

    def test_no_hits(self):
        """Return an empty list when no evidence is found."""
        self.search.retrieve.return_value = []

        result = self.tool.handler(query="unknown", limit=3)

        self.assertEqual(result, [])

    def test_strips_query_and_accepts_limit_boundaries(self):
        """Verify whitespace normalization and valid limit boundaries."""
        for limit in (1, 20):
            with self.subTest(limit=limit):
                args = self.tool.args_schema(
                    query="  RAG  ",
                    limit=limit,
                )

                self.assertEqual(args.query, "RAG")
                self.assertEqual(args.limit, limit)

    def test_rejects_invalid_arguments(self):
        """Reject invalid arguments before tool execution."""
        invalid = [
            {"query": "   ", "limit": 2},            # Blank query
            {"query": "RAG", "limit": 0},            # Below minimum
            {"query": "RAG", "limit": 21},           # Above maximum
            {"query": "RAG", "limit": "3"},          # String instead of int
            {"query": "RAG", "limit": True},         # Boolean instead of int
            {"query": "RAG", "limit": 2, "extra": 1},  # Unexpected field
            {"query": "RAG"},                        # Missing required field
        ]

        for params in invalid:
            with self.subTest(params=params):
                with self.assertRaises(ValidationError):
                    self.tool.args_schema(**params)


if __name__ == "__main__":
    unittest.main()