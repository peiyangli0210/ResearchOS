import math
import unittest

from chunking_demo import (
    CountEncoder,
    EVIDENCE,
    QUESTION,
    TEXT,
)

from retrieval.chunk_search import ChunkSearch

from retrieval.fixed_chunking import (
    split_words,
    window_ranges,
)


def sample(text=TEXT, **overrides):

    opts = dict(
        doc_id="demo-v1",
        page=1,
        section="Setup",
        size=6,
        overlap=2,
    )

    return split_words(
        text,
        **(opts | overrides),
    )


class FixedChunkingTests(unittest.TestCase):

    def test_ranges(self):

        self.assertEqual(
            list(window_ranges(12, 6, 2)),
            [(0, 6), (4, 10), (8, 12)],
        )

        self.assertEqual(
            list(window_ranges(12, 6)),
            [(0, 6), (6, 12)],
        )

    def test_no_overlap_only_tail(self):

        self.assertEqual(
            list(window_ranges(10, 6, 2)),
            [(0, 6), (4, 10)],
        )

        self.assertEqual(
            list(window_ranges(6, 6, 5)),
            [(0, 6)],
        )

    def test_empty_short_and_single_unit(self):

        self.assertEqual(
            list(window_ranges(0, 3)),
            [],
        )

        self.assertEqual(
            sample("  \n   "),
            [],
        )

        self.assertEqual(
            list(window_ranges(2, 6, 2)),
            [(0, 2)],
        )

        self.assertEqual(
            list(window_ranges(3, 1)),
            [(0, 1), (1, 2), (2, 3)],
        )

    def test_fail_fast_on_invalid_parameters(self):

        invalid_args = [
            (-1, 3, 1),
            (3, 0, 0),
            (2, 4, 4),
            (5, 4, 5),
            (4, 3, -1),
            (2, True, 0),
            (1, 2, 0.5),
            (True, 2, 1),
        ]

        for args in invalid_args:

            with self.subTest(args=args):

                with self.assertRaises(ValueError):
                    list(window_ranges(*args))

        with self.assertRaises(ValueError):
            sample(char_offset=-1)

    def test_coverage_and_closed_forms(self):

        for n in range(51):

            for size in range(1, 13):

                for overlap in range(size):

                    spans = list(
                        window_ranges(n, size, overlap)
                    )

                    step = size - overlap

                    # Validate the chunk count formula
                    count = (
                        1 + math.ceil(
                            max(0, n - size) / step
                        )
                        if n else 0
                    )

                    self.assertEqual(
                        len(spans),
                        count,
                    )

                    # Validate total processing length
                    self.assertEqual(
                        sum(b - a for a, b in spans),
                        n + max(0, count - 1) * overlap,
                    )

                    # Verify every position is covered
                    covered = {
                        i
                        for a, b in spans
                        for i in range(a, b)
                    }

                    self.assertEqual(
                        covered,
                        set(range(n)),
                    )

                    # Validate window boundaries
                    self.assertTrue(
                        all(
                            0 <= a < b <= n
                            and b - a <= size
                            for a, b in spans
                        )
                    )

                    # Validate adjacent overlaps
                    for (a, b), (c, d) in zip(
                        spans,
                        spans[1:],
                    ):
                        self.assertEqual(
                            b - c,
                            overlap,
                        )

                        self.assertGreater(d, b)

    def test_realistic_length(self):

        spans = list(
            window_ranges(10_000, 500, 100)
        )

        self.assertEqual(len(spans), 25)

        self.assertEqual(
            spans[-1],
            (9600, 10000),
        )

        self.assertEqual(
            sum(b - a for a, b in spans),
            12_400,
        )

    def test_source_locations_and_spacing(self):

        text = "  A  β\nC   D  "

        chunks = sample(
            text,
            size=3,
            overlap=1,
            char_offset=7,
        )

        self.assertEqual(
            [c.text for c in chunks],
            ["A  β\nC", "C   D"],
        )

        self.assertEqual(
            chunks[0].chunk_id,
            "demo-v1#p1:c9-15",
        )

        self.assertEqual(
            (chunks[0].page, chunks[0].section),
            (1, "Setup"),
        )

        self.assertNotEqual(
            sample(page=1)[0].chunk_id,
            sample(page=2)[0].chunk_id,
        )

        self.assertEqual(
            sample(),
            sample(),
        )

    def test_phrase_crosses_boundary(self):

        for overlap, covered in [
            (0, False),
            (1, False),
            (2, True),
        ]:

            chunks = sample(overlap=overlap)

            self.assertEqual(
                any(
                    EVIDENCE in c.text
                    for c in chunks
                ),
                covered,
            )

    def test_same_top_score_different_evidence(self):

        encoder = CountEncoder(TEXT)

        for overlap, full in [
            (1, False),
            (2, True),
        ]:

            search = ChunkSearch(
                sample(overlap=overlap),
                encoder,
            )

            hit = search.retrieve(
                QUESTION,
                limit=1,
            )[0]

            self.assertAlmostEqual(
                hit.score,
                1 / math.sqrt(3),
            )

            self.assertEqual(
                EVIDENCE in hit.chunk.text,
                full,
            )

    def test_span_guarantee(self):

        for size in range(1, 10):

            for width in range(1, size + 1):

                spans = list(
                    window_ranges(
                        32,
                        size,
                        width - 1,
                    )
                )

                # Every evidence span must fit in a window
                for i in range(32 - width + 1):

                    self.assertTrue(
                        any(
                            a <= i and i + width <= b
                            for a, b in spans
                        )
                    )


if __name__ == "__main__":
    unittest.main()