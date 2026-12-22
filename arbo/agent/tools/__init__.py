"""The agent's tools: file operations, search and a shell, all confined to one workspace.

The name, description and parameters of a tool are sent to the LLM with every request, so
their wording is part of the prompt.
"""

from __future__ import annotations

from pathlib import Path

from .base import Parameter, Tool
from .bash import BashTool
from .files import FileOperations
from .search import Search

__all__ = ["BashTool", "FileOperations", "Parameter", "Search", "Tool", "build_tools"]


def build_tools(workspace: Path, *, session_dir: Path) -> list[Tool]:
    """The tools of one attempt. ``session_dir`` is all of the host its shell can reach."""
    return [FileOperations(workspace), Search(workspace), BashTool(workspace, session_dir=session_dir)]
