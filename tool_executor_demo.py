import json

from schemas.tool_args import (
    PaperCountArgs,
    SearchPapersArgs
)

from tools.definition import ToolDefinition
from tools.registry import ToolRegistry
from tools.executor import ToolExecutor
from tools.paper_tools import (
    get_paper_count,
    search_papers
)


# Initialize the tool registry.
registry = ToolRegistry()

registry.register(
    ToolDefinition(
        name="get_paper_count",
        description="Retrieve paper count.",
        args_schema=PaperCountArgs,
        handler=get_paper_count
    )
)

registry.register(
    ToolDefinition(
        name="search_papers",
        description="Search papers by query.",
        args_schema=SearchPapersArgs,
        handler=search_papers
    )
)

# Inject the registry into the executor.
executor = ToolExecutor(registry)

# Simulate successful and failed LLM tool calls.
test_cases = [
    (
        "get_paper_count",
        '{"topic":"RAG"}'
    ),
    (
        "search_papers",
        '{"query":"Agent","limit":2}'
    ),
    (
        "search_papers",
        '{"query":"Agent","limit":100}'
    ),
    (
        "search_papers",
        '{"query":"Agent","limit":"5"}'
    ),
    (
        "unknown_tool",
        '{}'
    )
]

# Execute each simulated function call.
for index, (name, arguments) in enumerate(test_cases):

    output = executor.execute_call(
        name=name,
        arguments=arguments,
        call_id=f"call_{index}"
    )

    print("Tool:", name)

    # Deserialize the output for readable inspection.
    print(
        json.dumps(
            json.loads(output["output"]),
            indent=2
        )
    )

    print("-" * 40)