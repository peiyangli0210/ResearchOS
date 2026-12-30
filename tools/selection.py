"""Inspect a single model decision without executing a tool."""

from tools.registry import ToolRegistry


RULES = """Use the mock catalog for topic totals (RAG, Agent, LLM).
Use title search to list papers. For paper facts, retrieve passages.
Cite the supporting chunk_id and page. Say when evidence is missing.
Translate or rewrite supplied text directly. Ask if the paper is ambiguous."""


def select_action(
    llm,
    registry: ToolRegistry,
    question: str | list,
    **options
):
    """
    Request and validate one model decision.

    Args:
        llm: Object exposing a client and a model name.
        registry: Available tool definitions.
        question: A single question or a snapshot of the agent history.
        **options: Additional model request settings.

    Returns:
        The full response and either one function call or None.
    """

    # Send the question or history and available tool schemas.
    response = llm.client.responses.create(
        model=llm.model,
        instructions=RULES,
        input=question,
        tools=registry.get_schemas(),
        tool_choice="auto",
        parallel_tool_calls=False,
        **options
    )

    # Validate the response status before dispatching any tool.
    if response.status != "completed":
        raise RuntimeError(
            f"Model status: {response.status}"
        )

    # A reasoning item may appear before the function call.
    calls = [
        item for item in response.output
        if item.type == "function_call"
    ]

    # Enforce the single-action contract.
    if len(calls) > 1:
        raise RuntimeError(
            "Expected at most one call"
        )

    # Handle model refusals separately.
    # Some offline test messages have no content attribute.
    if any(
        part.type == "refusal"
        for item in response.output
        if item.type == "message"
        for part in getattr(item, "content", ())
    ):
        raise RuntimeError(
            "Model refused the request"
        )

    # Reject empty responses.
    if not calls and not (response.output_text or "").strip():
        raise RuntimeError(
            "No call or usable text"
        )

    # Keep the full response for the next turn.
    return response, calls[0] if calls else None