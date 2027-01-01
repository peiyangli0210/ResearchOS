import unittest
from dataclasses import replace

from evaluation.answer_metrics import Metrics, sample_results, score, task_success_rate
from evaluation.retention_cases import BACKUP, CASES, CHAT

GOLD = (CHAT, BACKUP)


class AnswerMetricsTests(unittest.TestCase):
    def test_six_runs(self):
        rows = sample_results()
        self.assertEqual(set(rows), set(CASES))
        self.assertEqual(rows["ok"], Metrics(1, 1, 1, 1, 1, True))
        self.assertAlmostEqual(task_success_rate(rows.values()), 1 / 6)
        self.assertIsNone(task_success_rate([]))

    def test_partial_answer(self):
        r = sample_results()["repeat"]
        self.assertEqual(r, Metrics(1, 0.5, 2 / 3, 1, 1, False))

    def test_correct_guess_without_evidence(self):
        r = score(GOLD, (BACKUP,), "complete", gold=GOLD)
        self.assertEqual(r, Metrics(1, 1, 1, 0.5, 0.5, False))

    def test_swapped_citations(self):
        answer = (replace(CHAT, source=BACKUP.source),
                  replace(BACKUP, source=CHAT.source))
        r = score(answer, GOLD, "complete", gold=GOLD)
        self.assertEqual(r, Metrics(1, 1, 1, 1, 0, False))

    def test_wrong_duration(self):
        answer = (BACKUP, replace(CHAT, days=90))
        r = score(answer, GOLD, "complete", gold=GOLD)
        self.assertEqual(r, Metrics(0.5, 0.5, 0.5, 0.5, 0.5, False))

    def test_duplicate(self):
        r = score((CHAT, BACKUP, CHAT), GOLD, "complete", gold=GOLD)
        self.assertEqual(r, Metrics(2 / 3, 1, 0.8, 1, 1, False))

    def test_no_claims(self):
        r = sample_results()["max_calls=6"]
        self.assertEqual(r, Metrics(None, 0, 0, None, None, False))

    def test_status_matters(self):
        self.assertFalse(score(GOLD, GOLD, "partial", gold=GOLD).success)


if __name__ == "__main__":
    unittest.main()