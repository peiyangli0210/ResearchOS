import json
import logging
from typing import Any

from pydantic import ValidationError

from tools.registry import ToolRegistry


logger = logging.getLogger(__name__)


class ToolExecutor:
    """
    Validate and execute registered tools.

    Responsibilities:
        Resolve registered tools.
        Validate model-generated arguments.
        Execute tool handlers.
        Handle execution errors.
        Build function call outputs.
    """

    def __init__(self, registry: ToolRegistry) -> None:
        """
        Initialize the executor with a tool registry.

        Args:
            registry: Registry containing available tools.
        """
        self._registry = registry

    @staticmethod
    def _failure(
        code: str,
        message: str
    ) -> dict[str, Any]:
        """
        Build a standardized tool failure result.

        Args:
            code: Machine-readable error code.
            message: Human-readable error description.

        Returns:
            Structured failure payload.
        """
        return {
            "success": False,
            "data": None,
            "error": {
                "code": code,
                "message": message
            }
        }

    def execute(
        self,
        name: str,
        arguments: str
    ) -> dict[str, Any]:
        """
        Execute a registered tool with validated arguments.

        Args:
            name: Tool name requested by the model.
            arguments: JSON-encoded function arguments.

        Returns:
            Structured success or failure payload.
        """

        # Step 1: Resolve the registered tool.
        try:
            tool = self._registry.get(name)

        except KeyError:
            return self._failure(
                "TOOL_NOT_FOUND",
                "Unknown tool."
            )

        # Step 2: Validate model-generated arguments.
        try:
            validated_args = (
                tool.args_schema.model_validate_json(
                    arguments
                )
            )

        except ValidationError:
            return self._failure(
                "INVALID_ARGUMENTS",
                "Arguments must match the tool schema."
            )

        # Step 3: Execute the local handler.
        try:
            result = tool.handler(
                **validated_args.model_dump()
            )

        except Exception as exc:
            logger.error(
                "Tool execution failed: %s",
                type(exc).__name__
            )

            return self._failure(
                "EXECUTION_ERROR",
                "Tool execution failed."
            )

        # Step 4: Return the standardized result.
        return {
            "success": True,
            "data": result,
            "error": None
        }

    def execute_call(
        self,
        name: str,
        arguments: str,
        call_id: str
    ) -> dict[str, Any]:
        """
        Execute a tool and build an OpenAI output item.

        Args:
            name: Requested tool name.
            arguments: JSON-encoded function arguments.
            call_id: Correlation ID of the function call.

        Returns:
            OpenAI-compatible function call output.
        """

        # Execute the tool and obtain its business result.
        result = self.execute(name, arguments)

        # Serialize the result into a JSON string.
        try:
            output = json.dumps(
                result,
                allow_nan=False
            )

        except (
            TypeError,
            ValueError,
            OverflowError,
            RecursionError
        ):
            output = json.dumps(
                self._failure(
                    "SERIALIZATION_ERROR",
                    "Tool result is not JSON serializable."
                )
            )

        # Construct the API-specific output item.
        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": output
        }