import json
import unittest

from types import SimpleNamespace as Item
from unittest.mock import Mock, patch

from agent.core import Agent

from agentic_rag_demo import (
    COUNT,
    replay_turn,
)

from evidence_demo import (
    QUESTION,
    SETUP,
)

from tool_selection_demo import build_registry


class AgentLoopTests(unittest.TestCase):

    def setUp(self):
        """Initialize a mock model and real tool registry."""

        self.client = Mock()

        self.create = self.client.responses.create

        self.create.side_effect = replay_turn

        self.agent = Agent(
            self.client,
            build_registry(),
            max_iterations=2
        )

    def test_count_round_trip(self):
        """Verify the complete count tool round trip."""

        answer = self.agent.run(COUNT)

        self.assertEqual(
            answer,
            "The mock catalog has 60 RAG papers."
        )

        self.assertEqual(
            self.create.call_count,
            2
        )

        # Inspect the second model request.
        history = self.create.call_args.kwargs["input"]

        call, result = history[-2:]

        self.assertEqual(
            call.type,
            "function_call"
        )

        self.assertEqual(
            result["type"],
            "function_call_output"
        )

        # Verify request and result correlation.
        self.assertEqual(
            result["call_id"],
            call.call_id
        )

        self.assertEqual(
            json.loads(result["output"])["data"],
            60
        )

    def test_passage_is_in_second_request(self):
        """Verify that retrieved evidence reaches the model."""

        answer = self.agent.run(QUESTION)

        history = self.create.call_args.kwargs["input"]

        rows = json.loads(
            history[-1]["output"]
        )["data"]

        self.assertEqual(
            rows[1]["text"],
            SETUP.text
        )

        self.assertIn(
            SETUP.chunk_id,
            answer
        )

    def test_changed_observation_changes_answer(self):
        """Detect hard-coded answers by changing the observation."""

        result = dict(
            type="function_call_output",
            call_id="call_count",
            output=json.dumps(
                dict(
                    success=True,
                    data=17,
                    error=None
                )
            )
        )

        with patch.object(
            self.agent._executor,
            "execute_call",
            return_value=result
        ):

            self.assertEqual(
                self.agent.run(COUNT),
                "The mock catalog has 17 RAG papers."
            )

    def test_tool_error_is_returned_to_model(self):
        """Verify that tool failures become observations."""

        first = replay_turn(
            input=[
                {
                    "role": "user",
                    "content": QUESTION
                }
            ]
        )

        # Simulate invalid model-generated arguments.
        first.output[0].arguments = (
            '{"query": "RAG", "limit": 0}'
        )

        self.create.side_effect = [
            first,
            Item(
                status="completed",
                output=[],
                output_text="Invalid limit."
            )
        ]

        self.agent.run(QUESTION)

        result = (
            self.create.call_args.kwargs["input"][-1]
        )

        self.assertEqual(
            json.loads(
                result["output"]
            )["error"]["code"],
            "INVALID_ARGUMENTS"
        )

    def test_last_turn_cannot_execute_a_tool(self):
        """Prevent tool execution without a remaining model turn."""

        agent = Agent(
            self.client,
            build_registry(),
            max_iterations=1
        )

        with patch.object(
            agent._executor,
            "execute_call"
        ) as execute:

            with self.assertRaisesRegex(
                RuntimeError,
                "Iteration limit"
            ):
                agent.run(COUNT)

            execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()