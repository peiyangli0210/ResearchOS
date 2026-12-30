import json
import unittest
from unittest.mock import Mock

from chunk_retrieval_demo import CHAT
from context_demo import QUESTION
from rag_demo import make_rag
from retrieval.rag_pipeline import INSUFFICIENT, RULES, WITHHELD, Claim, Draft


class RAGTests(unittest.TestCase):
    def setUp(self):
        self.rag = make_rag()
        self.parse = self.rag.llm.client.responses.parse

    def test_single(self):
        answer = self.rag.answer(CHAT, budget=28)
        self.assertIn("30 days. [1]", answer)
        self.assertIn("[1] agent-v1, p.2, Memory", answer)
        self.assertNotIn("backup-v1", answer)

    def test_both(self):
        answer = self.rag.answer(QUESTION, budget=28)
        self.assertIn("90 days. [1]", answer)
        self.assertIn("30 days. [2]", answer)

    def test_partial_and_prompt(self):
        answer = self.rag.answer(QUESTION, budget=27)
        self.assertIn("90 days", answer)
        self.assertIn("Insufficient evidence", answer)
        messages = self.parse.call_args.kwargs["input"]
        self.assertEqual(messages[0], {"role": "developer", "content": RULES})
        self.assertEqual(messages[1]["role"], "user")
        data = json.loads(messages[1]["content"])
        self.assertEqual(data["question"], QUESTION)
        self.assertNotIn("30 days", data["evidence"])

    def test_no_room_skips_generation(self):
        for budget in (0, 8):
            self.assertEqual(self.rag.answer(QUESTION, budget=budget), INSUFFICIENT)
        self.parse.assert_not_called()

    def test_irrelevant_context(self):
        self.assertEqual(self.rag.answer(QUESTION, budget=11), INSUFFICIENT)
        self.parse.assert_called_once()

    def test_bad_claims(self):
        for ref, quote, text in [
            (9, "30 days", "30 days"),
            (1, "90 days", "90 days"),
            (1, "", "30 days"),
            (1, "30 days", "90 days"),
            (1, "0 days", "0 days"),
            (1, "30 days", "30 days [9]"),
        ]:
            claim = Claim(ref=ref, quote=quote, statement=text)
            draft = Draft(status="complete", claims=[claim])
            self.rag.llm.generate_structured = Mock(return_value=draft)
            self.assertEqual(self.rag.answer(CHAT, budget=28), WITHHELD)

    def test_provider_error_is_not_missing_evidence(self):
        self.parse.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.rag.answer(CHAT)


if __name__ == "__main__":
    unittest.main()