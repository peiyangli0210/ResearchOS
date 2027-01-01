import unittest
from dataclasses import replace

from evaluation.retention_cases import BACKUP, CASES, CHAT, QUESTION
from reliability_demo import QUESTION as DEMO_QUESTION, SOURCES, demo


class RetentionCaseTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(QUESTION, DEMO_QUESTION)
        self.assertEqual(set(CASES), {
            "ok", "repeat", "empty", "error", "max_calls=6", "max_tokens=355"
        })

    def test_labels_match_source_documents(self):
        pages = {(s.doc_id, s.page, s.section): s.text for s in SOURCES}
        for fact in (CHAT, BACKUP):
            text = pages[fact.source]
            self.assertIn(fact.subject, text)
            self.assertIn(f"{fact.days} days", text)

    def test_swapped_days_and_sources(self):
        gold = CASES["ok"].expected
        wrong = (replace(CHAT, days=90), replace(BACKUP, days=30))
        self.assertCountEqual([f.days for f in wrong], [f.days for f in gold.facts])
        self.assertFalse(gold.matches_facts(wrong))
        self.assertFalse(gold.matches_facts((
            replace(CHAT, source=BACKUP.source), replace(BACKUP, source=CHAT.source)
        )))

    def test_order_and_coverage(self):
        gold = CASES["ok"].expected
        self.assertTrue(gold.matches_facts((CHAT, BACKUP)))
        self.assertFalse(gold.matches_facts((BACKUP,)))
        self.assertFalse(gold.matches_facts((CHAT, BACKUP, BACKUP)))
        partial = CASES["repeat"].expected
        self.assertTrue(partial.matches_facts((BACKUP,)))
        self.assertFalse(partial.matches_facts((BACKUP, CHAT)))

    def test_offline_behavior(self):
        for name, case in CASES.items():
            with self.subTest(case=name):
                self.assertIn(case.inputs["case"], {"ok", "repeat", "empty", "error"})
                r = demo(**case.inputs)
                e = case.expected
                self.assertEqual((r.stop, r.status, r.calls), (e.stop, e.status, e.calls))
                if e.last_event is not None:
                    self.assertEqual(r.trace[-1], e.last_event)
                if e.tokens is not None:
                    self.assertEqual(r.tokens, e.tokens)
                if not e.facts:
                    self.assertEqual(r.text, e.notice)
                elif e.notice:
                    self.assertIn(e.notice, r.text)


if __name__ == "__main__":
    unittest.main()