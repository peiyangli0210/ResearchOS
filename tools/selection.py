"""Inspect a single model decision without executing a tool."""

from tools.registry import ToolRegistry


RULES = """Use the mock catalog for topic totals (RAG, Agent, LLM).
Use title search to list papers. For a fact inside a paper, seek a passage.
Translate or rewrite supplied text directly. Ask if the paper is ambiguous."""


def select_action(
    llm,
    registry: ToolRegistry,
    question: str
):

    # Send the question and available tool schemas.
    response = llm.client.responses.create(
        model=llm.model,
        instructions=RULES,
        input=question,
        tools=registry.get_schemas(),
        tool_choice="auto",
        parallel_tool_calls=False,
    )

    # Validate the response status.
    if response.status != "completed":
        raise RuntimeError(
            f"Response status: {response.status}"
        )

    # A reasoning item may appear before the function call.
    calls = [
        x for x in response.output
        if x.type == "function_call"
    ]

    # Enforce the single-action contract.
    if len(calls) > 1:
        raise RuntimeError("Expected at most one call")

    # Handle model refusals separately.
    if any(
        p.type == "refusal"
        for x in response.output
        if x.type == "message"
        for p in x.content
    ):
        raise RuntimeError("Model refused the request")

    # Reject empty responses.
    if not calls and not response.output_text.strip():
        raise RuntimeError("No call or usable text")

    # Keep the full response for the next turn.
    return response, calls[0] if calls else None