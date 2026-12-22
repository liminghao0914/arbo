"""The interface of the agent's tools.

A tool has a name, a description, parameters and an ``_execute`` method. The agent loop sends
the first three to the LLM as a function schema and calls ``_execute`` with the arguments the
LLM returns.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Parameter:
    """One parameter of a tool as the LLM sees it. ``type`` is a JSON Schema type."""

    name: str
    type: str
    description: str
    required: bool = False
    default: Any = None
    enum: tuple[Any, ...] | None = None
    min_value: int | None = None
    max_value: int | None = None
    min_length: int | None = None
    max_length: int | None = None

    def schema(self) -> dict[str, Any]:
        out: dict[str, Any] = {"description": self.description, "type": self.type}
        optional = {"enum": list(self.enum) if self.enum else None, "default": self.default,
                    "minimum": self.min_value, "maximum": self.max_value,
                    "minLength": self.min_length, "maxLength": self.max_length}
        out.update({key: value for key, value in optional.items() if value is not None})
        return out


class Tool(ABC):
    """Base class of the agent's tools. A tool works in the workspace of one attempt."""

    name: str
    description: str
    parameters: tuple[Parameter, ...]

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace).resolve()

    def schema(self) -> dict[str, Any]:
        """The OpenAI function-calling schema of this tool."""
        parameters: dict[str, Any] = {"type": "object",
                                      "properties": {p.name: p.schema() for p in self.parameters}}
        required = [p.name for p in self.parameters if p.required]
        if required:
            parameters["required"] = required
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": parameters}}

    @abstractmethod
    def _execute(self, **kwargs: Any) -> Any:
        """Run the tool with the arguments of one call."""
