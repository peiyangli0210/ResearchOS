import json
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent.core import Agent
from tools.research_registry import build_research_registry


def tool_response(
    name: str,
    arguments: str,
    call_id: str,
    status: str = "completed"
) -> SimpleNamespace:
    """
    Construct a fake model response requesting a tool.

    Args:
        name: Requested tool name.
        arguments: JSON-encoded tool arguments.
        call_id: Function call correlation ID.
        status: Simulated model response status.

    Returns:
        A lightweight fake model response.
    """

    return SimpleNamespace(
        status=status,
        output=[
            SimpleNamespace(
                type="reasoning"
            ),
            SimpleNamespace(
                type="function_call",
                name=name,
                arguments=arguments,
                call_id=call_id
            )
        ],
        output_text=""
    )


def final_response(text: str) -> SimpleNamespace:
    """
    Construct a fake model response with a final answer.

    Args:
        text: Final response text.

    Returns:
        A completed response without function calls.
    """

    return SimpleNamespace(
        status="completed",
        output=[
            SimpleNamespace(type="message")
        ],
        output_text=text
    )


class TestAgent(unittest.TestCase):
    """Test agent orchestration without external API calls."""

    def setUp(self) -> None:
        """Initialize an agent with a mock model client."""

        self.client = Mock()

        self.agent = Agent(
            client=self.client,
            registry=build_research_registry(),
            max_iterations=3
        )

    def test_direct_answer(self) -> None:
        """Return immediately when no tool is requested."""

        # Configure a direct model response.
        self.client.responses.create.return_value = (
            final_response(
                "RAG means retrieval-augmented generation."
            )
        )

        answer = self.agent.run("What is RAG?")

        # Verify the returned answer.
        self.assertIn("retrieval-augmented", answer)

        # Verify that the loop stopped after one request.
        self.assertEqual(
            self.client.responses.create.call_count,
            1
        )

    def test_two_tool_calls(self) -> None:
        """Verify sequential tools and conversation history."""

        create = self.client.responses.create

        # Configure three consecutive model responses.
        create.side_effect = [
            tool_response(
                "get_paper_count",
                '{"topic":"Agent"}',
                "call_001"
            ),
            tool_response(
                "search_papers",
                '{"query":"Agent","limit":3}',
                "call_002"
            ),
            final_response(
                "Found 85 mock papers."
            )
        ]

        # Run the agent using real local tools.
        answer = self.agent.run(
            "Count and search Agent papers."
        )

        # Verify the final response.
        self.assertEqual(
            answer,
            "Found 85 mock papers."
        )

        self.assertEqual(create.call_count, 3)

        # Inspect the second model request.
        second_input = (
            create.call_args_list[1].kwargs["input"]
        )

        # Verify that reasoning and function call
        # items were preserved.
        self.assertEqual(
            second_input[-3].type,
            "reasoning"
        )

        self.assertEqual(
            second_input[-2].call_id,
            "call_001"
        )

        # Verify tool result correlation.
        self.assertEqual(
            second_input[-1]["call_id"],
            "call_001"
        )

        # Verify the actual local tool result.
        first_result = json.loads(
            second_input[-1]["output"]
        )

        self.assertEqual(first_result["data"], 85)

        # Inspect the third model request.
        third_input = (
            create.call_args_list[2].kwargs["input"]
        )

        self.assertEqual(
            third_input[-1]["call_id"],
            "call_002"
        )

        second_result = json.loads(
            third_input[-1]["output"]
        )

        # Verify the number of returned paper titles.
        self.assertEqual(
            len(second_result["data"]),
            3
        )

    def test_incomplete_response(self) -> None:
        """Prevent tool execution after an incomplete response."""

        self.client.responses.create.return_value = (
            tool_response(
                "get_paper_count",
                '{"topic":"Agent"}',
                "call_001",
                status="incomplete"
            )
        )

        # Temporarily replace the executor method.
        with patch.object(
            self.agent._executor,
            "execute_call"
        ) as execute:

            # Verify that the agent rejects the response.
            with self.assertRaisesRegex(
                RuntimeError,
                "Model status"
            ):
                self.agent.run("Count papers.")

            # Verify that no tool was executed.
            execute.assert_not_called()

    def test_iteration_limit(self) -> None:
        """Stop the loop when its request limit is reached."""

        # Make every model request return a tool call.
        self.client.responses.create.return_value = (
            tool_response(
                "get_paper_count",
                '{"topic":"Agent"}',
                "call_001"
            )
        )

        # Observe executor calls while preserving behavior.
        with patch.object(
            self.agent._executor,
            "execute_call",
            wraps=self.agent._executor.execute_call
        ) as execute:

            # Verify termination when the limit is reached.
            with self.assertRaisesRegex(
                RuntimeError,
                "Iteration limit"
            ):
                self.agent.run("Count papers.")

            # The final round must not execute another tool.
            self.assertEqual(execute.call_count, 2)

        # Verify the maximum number of model requests.
        self.assertEqual(
            self.client.responses.create.call_count,
            3
        )

    def test_history_isolation(self) -> None:
        """Ensure independent agent runs do not share history."""

        create = self.client.responses.create

        # The first task requires a tool and a final answer.
        # The second task returns a direct answer.
        create.side_effect = [
            tool_response(
                "get_paper_count",
                '{"topic":"Agent"}',
                "call_001"
            ),
            final_response("85"),
            final_response("Other answer")
        ]

        # Execute two independent tasks.
        self.agent.run("Count Agent papers.")
        self.agent.run("Explain RAG.")

        # Inspect the initial request of the second task.
        second_run_input = (
            create.call_args_list[2].kwargs["input"]
        )

        # Only developer and user messages should exist.
        self.assertEqual(
            len(second_run_input),
            2
        )

        self.assertEqual(
            second_run_input[-1]["content"],
            "Explain RAG."
        )