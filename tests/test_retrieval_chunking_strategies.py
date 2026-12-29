import unittest

from chunking_strategies_demo import (
    GOLD,
    MODES,
    TEXT,
    compare,
)

from retrieval.chunking_strategies import split_chunks
from retrieval.fixed_chunking import split_words


META = dict(
    doc_id="doc",
    page=2,
    section="Test",
    char_offset=10,
)


class StrategyTests(unittest.TestCase):

    def test_boundaries(self):

        expected = {
            "fixed": [12, 12],
            "sentence": [8, 11, 5],
            "recursive": [8, 6, 10],
            "semantic": [4, 10, 10],
        }

        for mode in MODES:

            chunks, hit = compare(mode)

            lengths = [
                len(c.text.split())
                for c in chunks
            ]

            self.assertEqual(
                lengths,
                expected[mode],
            )

            self.assertEqual(
                GOLD in hit.chunk.text,
                mode == "semantic",
            )

    def test_threshold(self):

        for threshold, full in [
            (0.60, False),
            (0.70, True),
            (0.80, True),
            (0.81, False),
        ]:

            chunks, _ = compare(
                "semantic",
                threshold,
            )

            self.assertEqual(
                any(GOLD in c.text for c in chunks),
                full,
            )

    def test_fixed_compatibility(self):

        actual = split_chunks(
            TEXT,
            strategy="fixed",
            size=12,
            **META,
        )

        expected = split_words(
            TEXT,
            size=12,
            **META,
        )

        self.assertEqual(
            actual,
            expected,
        )

    def test_long_sentence_and_offsets(self):

        text = "  A  B C D E.\n\nF G."

        for mode in MODES:

            chunks = split_chunks(
                text,
                size=2,
                strategy=mode,
                **META,
                embed_batch=lambda xs: [[1]] * len(xs),
            )

            self.assertEqual(
                chunks[0].chunk_id,
                "doc#p2:c12-16",
            )

            self.assertEqual(
                chunks[0].text,
                "A  B",
            )

            # Check the chunk size limit
            self.assertTrue(
                all(
                    1 <= len(c.text.split()) <= 2
                    for c in chunks
                )
            )

            # Verify no words are lost
            self.assertEqual(
                " ".join(
                    c.text for c in chunks
                ).split(),
                text.split(),
            )

    def test_empty_and_invalid(self):

        self.assertEqual(
            split_chunks(
                "  ",
                size=5,
                **META,
            ),
            [],
        )

        for args in (
            dict(size=0),
            dict(size=3, strategy="bad"),
            dict(size=3, strategy="semantic"),
        ):

            with self.assertRaises(ValueError):

                split_chunks(
                    TEXT,
                    **META,
                    **args,
                )

    def test_invalid_embeddings(self):

        invalid_rows = (
            [[1]],
            [[0], [1]],
            [[1, 0], [1]],
        )

        for rows in invalid_rows:

            with self.assertRaises(ValueError):

                split_chunks(
                    "A. B.",
                    size=3,
                    strategy="semantic",
                    **META,
                    embed_batch=lambda xs: rows,
                )


if __name__ == "__main__":
    unittest.main()