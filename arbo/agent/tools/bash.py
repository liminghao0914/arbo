"""The agent's shell tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..sandbox import run_command
from .base import Parameter, Tool

_TIMEOUT_S = 600


class BashTool(Tool):
    """Runs the agent's shell commands in its workspace, inside the sandbox of
    :mod:`arbo.agent.sandbox`: the session directory is all of the host a command can reach."""

    name = "bash"
    description = (
        "Execute shell commands safely. Use this to run system commands, "
        "list files, check system info, process text with command-line tools, "
        "and perform other shell operations."
    )
    parameters = (
        Parameter("command", "string", "The shell command to execute", required=True,
                  min_length=1, max_length=200000),
        Parameter("timeout_s", "integer", f"Timeout in seconds (default {_TIMEOUT_S}, max {_TIMEOUT_S})",
                  default=_TIMEOUT_S, min_value=1, max_value=_TIMEOUT_S),
        Parameter("cwd", "string", "Working directory (absolute path, or relative to the workspace)"),
    )

    def __init__(self, workspace: Path, *, session_dir: Path) -> None:
        super().__init__(workspace)
        self.session_dir = Path(session_dir).resolve()

    def _execute(self, command: str, timeout_s: int | None = None, cwd: str | None = None,
                 **_: Any) -> dict[str, Any]:
        """Run one command and return its stdout, stderr and exit code."""
        return run_command(
            command,
            timeout=min(int(timeout_s or _TIMEOUT_S), _TIMEOUT_S),
            cwd=str((self.workspace / cwd).resolve()) if cwd else str(self.workspace),
            session_dir=str(self.session_dir),
        )
