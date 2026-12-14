import time

from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env.
load_dotenv()

# Initialize the OpenAI API client.
client = OpenAI()

MODEL = "gpt-5.4-mini"

# Define a scheduling problem with a verifiable answer.
prompt = """
There are two identical workers and five independent
tasks with durations of 9, 8, 7, 6, and 4 minutes.

Each worker can execute only one task at a time.
Tasks cannot be interrupted.

Find the minimum time required to finish all tasks.
Provide the answer and a concise explanation.
"""


def evaluate_reasoning(effort: str) -> dict:
    """
    Evaluate a model with a specific reasoning effort.

    Args:
        effort: The reasoning effort level.

    Returns:
        A dictionary containing the model answer,
        response status, latency, and token usage.
    """

    # Record the start time using a monotonic clock.
    start = time.perf_counter()

    # Send a synchronous inference request.
    response = client.responses.create(
        model=MODEL,
        input=prompt,

        # Configure the reasoning effort.
        reasoning={"effort": effort},

        # Limit reasoning and other output tokens.
        max_output_tokens=8192
    )

    # Calculate end-to-end request latency.
    latency = time.perf_counter() - start

    # Retrieve token usage information.
    usage = response.usage

    if usage is None:
        raise RuntimeError("Token usage is unavailable")

    # Retrieve the internal reasoning token count.
    reasoning_tokens = (
        usage.output_tokens_details.reasoning_tokens
    )

    # Estimate cost using standard uncached token rates.
    cost = (
        usage.input_tokens * 0.75
        + usage.output_tokens * 4.50
    ) / 1_000_000

    # Return structured experiment metrics.
    return {
        "effort": effort,
        "status": response.status,
        "answer": response.output_text,
        "latency": round(latency, 3),
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "estimated_cost": cost
    }


# Compare three different reasoning configurations.
for effort in ["none", "low", "high"]:

    # Execute one benchmark trial.
    result = evaluate_reasoning(effort)

    # Print all collected experiment metrics.
    for key, value in result.items():
        print(f"{key}: {value}")

    print("-" * 50)