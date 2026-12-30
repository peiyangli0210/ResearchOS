"""Offline tests for model request, decision parsing, and controlled replay."""

import io
import json
import unittest

from contextlib import redirect_stdout
from types import SimpleNamespace as Item
from unittest.mock import Mock

from evidence_demo import QUESTION, SETUP
from tool_selection_demo import build_registry, replay
from tools.executor import ToolExecutor
from tools.selection import RULES, select_action


def example_call():
    """Create a simulated function call."""

    return Item(
        type="function_call",
        call_id="call_evidence",
        name="search_research_evidence",
        arguments=json.dumps({
            "query": QUESTION,
            "limit": 2
        })
    )


class ToolSelectionTests(unittest.TestCase):

    def setUp(self):
        """Initialize the registry and mock LLM client."""

        self.registry = build_registry()

        self.llm = Item(
            client=Mock(),
            model="offline"
        )

        self.create = self.llm.client.responses.create

    def decide(self, *items, text="", status="completed"):
        """Simulate a model response and perform action selection."""

        self.create.return_value = Item(
            status=status,
            output=items,
            output_text=text
        )

        return select_action(
            self.llm,
            self.registry,
            QUESTION
        )

    def test_request_sends_definitions_only(self):
        """Verify that only tool schemas are sent to the model."""

        self.decide(example_call())

        self.create.assert_called_once_with(
            model="offline",
            instructions=RULES,
            input=QUESTION,
            tools=self.registry.get_schemas(),
            tool_choice="auto",
            parallel_tool_calls=False,
        )

        specs = self.create.call_args.kwargs["tools"]

        self.assertEqual(
            {s["name"] for s in specs},
            {
                "get_paper_count",
                "search_papers",
                "search_research_evidence"
            }
        )

        for schema in specs:
            self.assertNotIn("handler", schema)
            self.assertTrue(schema["strict"])

        self.assertNotIn(
            SETUP.text,
            json.dumps(specs)
        )

    def test_reasoning_can_precede_call(self):
        """Verify that reasoning items can precede function calls."""

        call = example_call()

        response, chosen = self.decide(
            Item(type="reasoning"),
            call
        )

        self.assertIs(
            response,
            self.create.return_value
        )

        self.assertIs(chosen, call)

    def test_call_can_be_handed_to_real_executor(self):
        """Verify integration with the real tool executor."""

        _, call = self.decide(example_call())

        output = ToolExecutor(
            self.registry
        ).execute_call(
            call.name,
            call.arguments,
            call.call_id
        )

        self.assertEqual(
            output["call_id"],
            call.call_id
        )

        rows = json.loads(output["output"])["data"]

        self.assertEqual(
            rows[1]["chunk_id"],
            SETUP.chunk_id
        )

    def test_text_is_not_a_call(self):
        """Verify direct text responses without tool calls."""

        response, call = self.decide(
            Item(
                type="message",
                content=[
                    Item(type="output_text")
                ]
            ),
            text="Which paper?"
        )

        self.assertIsNone(call)

        self.assertEqual(
            response.output_text,
            "Which paper?"
        )

    def test_incomplete_response_never_dispatches(self):
        """Reject incomplete model responses."""

        with self.assertRaisesRegex(
            RuntimeError,
            "incomplete"
        ):
            self.decide(
                example_call(),
                status="incomplete"
            )

    def test_multiple_calls_break_the_single_action_contract(self):
        """Reject multiple calls in single-action mode."""

        with self.assertRaisesRegex(
            RuntimeError,
            "at most one"
        ):
            self.decide(
                example_call(),
                example_call()
            )

    def test_refusal_is_not_a_normal_text_answer(self):
        """Handle model refusals separately."""

        with self.assertRaisesRegex(
            RuntimeError,
            "refused"
        ):
            self.decide(
                Item(
                    type="message",
                    content=[
                        Item(type="refusal")
                    ]
                )
            )

    def test_empty_response_is_not_an_answer(self):
        """Reject responses without usable text or calls."""

        with self.assertRaisesRegex(
            RuntimeError,
            "No call"
        ):
            self.decide(
                Item(type="reasoning"),
                text="   "
            )

    def test_replay_is_deterministic(self):
        """Verify deterministic offline retrieval results."""

        out = io.StringIO()

        with redirect_stdout(out):
            replay(self.registry)

        self.assertEqual(
            out.getvalue().splitlines(),
            [
                "search_papers 2 success=True has_gold=False",
                "search_research_evidence 1 success=True has_gold=False",
                "search_research_evidence 2 success=True has_gold=True",
            ]
        )

    def test_invalid_argument_and_wrong_tool_are_distinct(self):
        """Distinguish invalid arguments from incorrect tool selection."""

        executor = ToolExecutor(self.registry)

        invalid = executor.execute(
            "search_research_evidence",
            json.dumps({
                "query": QUESTION,
                "limit": 0
            })
        )

        wrong = executor.execute(
            "search_papers",
            json.dumps({
                "query": QUESTION,
                "limit": 2
            })
        )

        self.assertEqual(
            invalid["error"]["code"],
            "INVALID_ARGUMENTS"
        )

        self.assertTrue(wrong["success"])

        self.assertIsInstance(
            wrong["data"][0],
            str
        )


if __name__ == "__main__":
    unittest.main()