from typing import Any

from tools.definition import ToolDefinition


class ToolRegistry:
    """
    Maintain registered tool definitions.

    Responsibilities:
        Register tools.
        Resolve tools by name.
        Export tool schemas for the LLM.
    """

    def __init__(self) -> None:
        """Initialize an empty registry."""
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        """
        Register a tool definition.

        Args:
            tool: Tool metadata, schema and handler.

        Raises:
            ValueError: If the tool name already exists.
        """

        if tool.name in self._tools:
            raise ValueError(
                f"Tool already registered: {tool.name}"
            )

        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition:
        """
        Resolve a registered tool.

        Args:
            name: Public tool name.

        Returns:
            The corresponding tool definition.

        Raises:
            KeyError: If the tool does not exist.
        """

        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")

        return self._tools[name]

    def contains(self, name: str) -> bool:
        """Return whether the tool is registered."""
        return name in self._tools

    def list_tools(self) -> list[str]:
        """Return all registered tool names."""
        return list(self._tools.keys())

    def get_schemas(self) -> list[dict[str, Any]]:
        """
        Export schemas for the OpenAI Responses API.

        Returns:
            A list of function tool definitions.
        """

        return [
            tool.to_openai_schema()
            for tool in self._tools.values()
        ]