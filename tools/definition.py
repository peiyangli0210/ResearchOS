from dataclasses import dataclass
from collections.abc import Callable
from inspect import signature
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True)
class ToolDefinition:
    """
    Describe a tool and bind its argument schema
    to a local callable implementation.
    """

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[..., Any]

    def __post_init__(self) -> None:
        """
        Check handler compatibility after initialization.

        Raises:
            TypeError: If the handler is not callable
                or cannot accept the schema fields.
        """

        if not callable(self.handler):
            raise TypeError("Handler must be callable")

        # Build placeholder arguments from model fields.
        placeholders = {
            name: None
            for name in self.args_schema.model_fields
        }

        # Check whether the handler accepts these arguments.
        # This does not execute the handler.
        signature(self.handler).bind(**placeholders)

    def to_openai_schema(self) -> dict[str, Any]:
        """
        Generate an OpenAI function tool definition.

        Returns:
            A dictionary representing the remote tool contract.
        """

        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.args_schema.model_json_schema(),
            "strict": True
        }