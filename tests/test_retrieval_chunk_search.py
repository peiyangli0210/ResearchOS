import unittest

from dataclasses import replace
from unittest.mock import Mock

from evidence_demo import (
    ABSTRACT,
    CHUNKS,
    DOC_ID,
    GOLD,
    QUESTION,
    SETUP,
    TITLE,
    DemoEncoder,
)

from retrieval.chunk_search import ChunkSearch
from retrieval.evaluation import score
from retrieval.paper_search import PaperSearch, exact


class ChunkSearchTests(unittest.TestCase):

    def test_title_does_not_contain_the_measurement(self):

        papers = PaperSearch(
            {DOC_ID: TITLE},
            DemoEncoder(),
        )

        hit = papers.retrieve(QUESTION, 1)[0]

        self.assertAlmostEqual(hit.score, 0.96)
        self.assertNotIn("100", hit.title)

    def test_both_passages_of_one_paper_survive(self):

        search = ChunkSearch(
            CHUNKS,
            DemoEncoder(),
        )

        hits = search.retrieve(QUESTION, 10)

        # Both chunks should be preserved
        self.assertEqual(
            [hit.chunk for hit in hits],
            [ABSTRACT, SETUP],
        )

        # Both chunks belong to the same document
        self.assertEqual(
            hits[0].chunk.doc_id,
            hits[1].chunk.doc_id,
        )

        # Verify original metadata
        self.assertEqual(hits[1].chunk.page, 4)

        self.assertEqual(
            hits[1].chunk.section,
            "3 Experiments",
        )

        # Verify cosine similarity
        self.assertAlmostEqual(
            hits[0].score,
            12 / 13,
        )

        self.assertAlmostEqual(
            hits[1].score,
            0.8,
        )

    def test_recall_tracks_the_labeled_passage(self):

        search = ChunkSearch(
            CHUNKS,
            DemoEncoder(),
        )

        for k, expected in [(1, 0), (2, 1)]:

            ids = [
                hit.chunk.chunk_id
                for hit in search.retrieve(QUESTION, k)
            ]

            self.assertEqual(
                score(ids, GOLD, k).recall,
                expected,
            )

    def test_bad_source(self):

        invalid_changes = [
            dict(page=False),
            dict(page=0),
            dict(text=" "),
            dict(doc_id=""),
            dict(chunk_id=""),
            dict(section=" "),
        ]

        for change in invalid_changes:

            with self.subTest(change=change):

                with self.assertRaises(ValueError):
                    replace(SETUP, **change)

    def test_empty_and_duplicate_inputs_fail_before_embedding(self):

        encoder = Mock()

        for chunks in (
            [],
            [ABSTRACT, ABSTRACT],
        ):

            with self.assertRaises(ValueError):
                ChunkSearch(chunks, encoder)

        # Invalid inputs should not consume embedding requests
        encoder.embed_batch.assert_not_called()

    def test_batch_length_mismatch(self):

        encoder = Mock()

        # Return only one vector for two chunks
        encoder.embed_batch.return_value = [[1, 0]]

        with self.assertRaises(ValueError):
            ChunkSearch(CHUNKS, encoder)

    def test_build_once_and_check_inputs(self):

        encoder = Mock(wraps=DemoEncoder())

        build = Mock(wraps=exact)

        search = ChunkSearch(
            iter(CHUNKS),
            encoder,
            build,
        )

        # Invalid queries should fail before embedding
        for query, k in (
            ("", 1),
            (" ", 3),
            (QUESTION, True),
            (QUESTION, 21),
        ):

            with self.assertRaises(ValueError):
                search.retrieve(query, k)

        encoder.embed.assert_not_called()

        # Execute two valid queries
        search.retrieve(QUESTION, 1)
        search.retrieve(QUESTION, 2)

        # Document embeddings should be generated once
        encoder.embed_batch.assert_called_once_with(
            [chunk.text for chunk in CHUNKS]
        )

        # Index should be constructed once
        build.assert_called_once()

        # Query embedding should run twice
        self.assertEqual(
            encoder.embed.call_count,
            2,
        )


if __name__ == "__main__":
    unittest.main()