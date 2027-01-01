import unittest

from reliability_demo import demo


class CallBudgetTests(unittest.TestCase):
    def test_five_calls_block_the_last_plan(self):
        r = demo(max_calls=5)
        self.assertEqual(r.calls, 5)
        self.assertEqual((r.stop, r.status), ("call_limit", "call_limit"))
        self.assertEqual(r.trace[-1], "plan:blocked")
        self.assertEqual(r.text, "")

    def test_seventh_call_unlocks_only_the_writer(self):
        six = demo(max_calls=6)
        seven = demo(max_calls=7)

        # Both runs must follow the same path up to the writer.
        self.assertEqual(six.trace[:-1], seven.trace[:-1])
        self.assertEqual((six.calls, seven.calls), (6, 7))
        self.assertEqual((six.stop, six.status), ("planner_done", "call_limit"))
        self.assertEqual(six.trace[-1], "write:blocked")
        self.assertEqual(six.text, "")

        self.assertEqual((seven.stop, seven.status), ("planner_done", "complete"))
        self.assertEqual(seven.trace[-1], "write:500")
        self.assertIn("90 days", seven.text)
        self.assertIn("30 days", seven.text)


if __name__ == "__main__":
    unittest.main()