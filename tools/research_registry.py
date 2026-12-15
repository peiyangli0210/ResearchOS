from schemas.tool_args import (
    PaperCountArgs,
    SearchPapersArgs
)

from tools.definition import ToolDefinition
from tools.registry import ToolRegistry

from tools.paper_tools import (
    get_paper_count,
    search_papers
)


def build_research_registry() -> ToolRegistry:
    """
    Create a registry populated with research tools.

    Returns:
        A new ToolRegistry containing all currently
        supported research tool definitions.
    """

    # Create an independent registry instance.
    registry = ToolRegistry()

    # Register the paper count tool.
    registry.register(
        ToolDefinition(
            name="get_paper_count",
            description=(
                "Retrieve a paper count from the mock database."
            ),
            args_schema=PaperCountArgs,
            handler=get_paper_count
        )
    )

    # Register the paper search tool.
    registry.register(
        ToolDefinition(
            name="search_papers",
            description=(
                "Search paper titles in the mock database."
            ),
            args_schema=SearchPapersArgs,
            handler=search_papers
        )
    )

    return registry