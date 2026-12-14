import time
from typing import Literal, TypeVar

from openai import OpenAI
from pydantic import BaseModel


# Define a generic type bounded by Pydantic BaseModel.
T = TypeVar("T", bound=BaseModel)

# Define supported reasoning levels for GPT-5.4 mini.
ReasoningEffort = Literal[
    "none", "low", "medium", "high", "xhigh"
]


class LLMClient:
    """Provide a unified interface for LLM interactions."""

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        client: OpenAI | None = None
    ):
        """
        Initialize the LLM client.

        Args:
            model: Model identifier used for inference.
            client: Optional injected OpenAI SDK client.
        """

        # Store the default model identifier.
        self.model = model

        # Use the injected client or create a new one.
        self.client = (
            client if client is not None
            else OpenAI(timeout=60.0, max_retries=0)
        )

    def generate_text(
        self,
        prompt: str,
        instructions: str = "You are a smart and helpful assistant.",
        effort: ReasoningEffort = "low",
        max_output_tokens: int = 2048
    ) -> str:
        """
        Generate a plain-text response.

        Args:
            prompt: User input sent to the model.
            instructions: Application-level instructions.
            effort: Reasoning effort level.
            max_output_tokens: Maximum output token budget.

        Returns:
            The generated text.
        """

        # Record the request start time.
        start = time.perf_counter()

        # Send an inference request to the LLM.
        response = self.client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "developer",
                    "content": instructions
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            reasoning={"effort": effort},
            max_output_tokens=max_output_tokens
        )

        # Record request metrics.
        self._log_usage(response, start)

        # Validate the response status.
        self._check_response(response)

        # Reject responses without usable text.
        if not response.output_text:
            raise RuntimeError("Empty text response")

        # Return the generated text to the caller.
        return response.output_text

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        instructions: str = "Follow the provided schema.",
        effort: ReasoningEffort = "low",
        max_output_tokens: int = 2048
    ) -> T:
        """
        Generate a structured response.

        Args:
            prompt: User input sent to the model.
            schema: Pydantic class defining the output.
            instructions: Application-level instructions.
            effort: Reasoning effort level.
            max_output_tokens: Maximum output token budget.

        Returns:
            A validated instance of the provided schema.
        """

        # Record the request start time.
        start = time.perf_counter()

        # Request a structured model response.
        response = self.client.responses.parse(
            model=self.model,
            input=[
                {
                    "role": "developer",
                    "content": instructions
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            text_format=schema,
            reasoning={"effort": effort},
            max_output_tokens=max_output_tokens
        )

        # Record request metrics.
        self._log_usage(response, start)

        # Validate the response status.
        self._check_response(response)

        # Reject responses without a parsed object.
        if response.output_parsed is None:
            raise RuntimeError("No structured output returned")

        # Return the validated business object.
        return response.output_parsed

    def _check_response(self, response) -> None:
        """
        Validate the execution status of an API response.

        Args:
            response: OpenAI response object.

        Raises:
            RuntimeError: If the request did not complete
                successfully or the model refused.
        """

        # Detect incomplete or failed responses.
        if response.status != "completed":
            raise RuntimeError(
                f"LLM request failed: "
                f"status={response.status}, "
                f"details={response.incomplete_details}"
            )

        # Inspect output items for model refusals.
        for item in response.output:
            if item.type == "message":
                for content in item.content:
                    if content.type == "refusal":
                        raise RuntimeError(
                            "Model refused the request"
                        )

    def _log_usage(self, response, start: float) -> None:
        """
        Record latency and token consumption.

        Args:
            response: OpenAI response object.
            start: Request start time from perf_counter.
        """

        # Calculate end-to-end request latency.
        latency = time.perf_counter() - start

        # Print basic request information.
        print(f"[LLM] Model: {response.model}")
        print(f"[LLM] Status: {response.status}")
        print(f"[LLM] Latency: {latency:.3f}s")

        # Skip token logging if usage is unavailable.
        usage = response.usage

        if usage is None:
            return

        # Retrieve internal reasoning token consumption.
        reasoning_tokens = (
            usage.output_tokens_details.reasoning_tokens
        )

        # Print token usage metrics.
        print(f"[LLM] Input tokens: {usage.input_tokens}")
        print(f"[LLM] Output tokens: {usage.output_tokens}")
        print(f"[LLM] Reasoning tokens: {reasoning_tokens}")
        print(f"[LLM] Total tokens: {usage.total_tokens}")