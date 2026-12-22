"""One attempt: the agent runs once in its workspace."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from arbo.config import LLMConfig
from arbo.prompts import instruction

from .llm import create_adapter
from .runner import MODEL_STOP, AgentRunner
from .tools import build_tools

class AttemptFailed(Exception):
    """The attempt left nothing to evaluate. The message says why."""


def run_attempt(
    *,
    llm: LLMConfig,
    workspace: Path,
    task_prompt: str,
    search_mode: str,
    max_turns: int,
    candidate_folder: str,
    on_progress: Callable[[str, str], None],
) -> None:
    """Run the agent once in ``workspace``, until it stops or has used ``max_turns`` tool-calling turns.

    ``candidate_folder`` is the only candidate folder it may write to in this attempt, and
    ``on_progress`` receives ``(phase, detail)`` for every step. Raises :class:`AttemptFailed`
    when the agent could not be started, crashed, or ran out of turns.
    """
    system_prompt, initial_message = instruction(task_prompt=task_prompt, search_mode=search_mode,
                                                 max_turns=max_turns)
    try:
        stop_reason = AgentRunner(
            create_adapter(llm),
            system_prompt=system_prompt,
            initial_message=initial_message,
            max_turns=max_turns,
            tools=build_tools(workspace, session_dir=workspace.parent),
            candidate_folder=candidate_folder,
            on_progress=on_progress,
        ).run()
    except Exception as exc:
        raise AttemptFailed(f"{type(exc).__name__}: {exc}") from exc
    if stop_reason != MODEL_STOP:
        raise AttemptFailed("the agent ran out of turns")
