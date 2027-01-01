import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from pydantic import ValidationError

from session_memory import (
    ConversationState, InMemoryMemoryStore, MemoryConflict,
    Message, SessionKey, SessionMemory,
)


class MemoryStoreTest(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryMemoryStore()
        self.mem = SessionMemory(self.store)
        self.key = SessionKey(user_id="alice", session_id="A")
        self.base = self.mem.load(self.key)

    def first_turn(self):
        return self.mem.record_turn(
            self.base, "How long are conversations retained?", "30 days.",
            aspect="retention",
        )

    def test_two_turns_and_shared_store(self):
        first = self.first_turn()
        other = SessionMemory(self.store)
        self.assertEqual(other.load(self.key), first)
        self.assertEqual(other.follow_up(self.key, "backup"), "backup retention")
        second = other.record_turn(
            first, "What about backups?", "90 days.", aspect="retention"
        )
        self.assertEqual(self.mem.load(self.key), second)
        self.assertEqual((self.base.version, first.version, second.version), (0, 1, 2))
        self.assertEqual(len(first.messages), 2)
        self.assertEqual([m.role for m in second.messages], ["user", "assistant"] * 2)
        self.assertEqual(second.messages[-1].content, "90 days.")

    def test_isolation(self):
        self.first_turn()
        for user, session in [("alice", "B"), ("bob", "A")]:
            key = SessionKey(user_id=user, session_id=session)
            self.assertEqual(self.mem.load(key), ConversationState(key=key))

    def test_snapshot_and_json(self):
        first = self.first_turn()
        with self.assertRaises(ValidationError):
            first.messages[0].content = "Changed"
        restored = ConversationState.model_validate_json(first.model_dump_json())
        self.assertEqual(restored, first)

    def test_invalid_turn_writes_nothing(self):
        with self.assertRaises(ValidationError):
            Message(role="tool", content="raw output")
        with self.assertRaises(ValidationError):
            self.mem.record_turn(self.base, "Question", "  ", aspect="retention")
        self.assertEqual(self.mem.load(self.key), self.base)

    def test_changed_focus_rejects_a_stale_answer(self):
        first = self.first_turn()
        self.mem.remember(self.key, "frequency")
        with self.assertRaises(MemoryConflict):
            self.mem.record_turn(first, "What about backups?", "90 days.",
                                 aspect="retention")
        current = self.mem.load(self.key)
        self.assertEqual(current.messages, first.messages)
        self.assertEqual(self.mem.follow_up(self.key, "backup"), "backup frequency")
        saved = self.mem.record_turn(
            current, "What about backups?", "Daily.", aspect="frequency"
        )
        self.assertEqual(saved.messages[-1].content, "Daily.")

    def test_clear_focus(self):
        first = self.first_turn()
        self.mem.record_turn(first, "New topic", "Go ahead.", aspect=None)
        self.assertIsNone(self.mem.follow_up(self.key, "backup"))

    def test_concurrent_writers(self):
        barrier = Barrier(2, timeout=5)

        def write(label):
            base = self.mem.load(self.key)
            barrier.wait()  # Both writers have read v0.
            try:
                return self.mem.record_turn(base, label, label, aspect=None)
            except MemoryConflict:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(write, ["A", "B"]))
        self.assertEqual(results.count(None), 1)
        saved = self.mem.load(self.key)
        self.assertIn(saved, results)
        self.assertEqual((saved.version, len(saved.messages)), (1, 2))
        self.assertEqual(saved.messages[0].content, saved.messages[1].content)


if __name__ == "__main__":
    unittest.main()