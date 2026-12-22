"""The texts the agent reads, as the appendix of the paper prints them.

    instruction.md             the instruction file: YAML front matter, then the system prompt.
                               ``initial_message`` in the front matter is the first user message
    task_prompt.txt            the task prompt, which carries the task specification
    search_mode_guidance.txt   what the schedule's two modes mean and how they map to git

The first two are Jinja templates. A change to any of these texts changes the method.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from jinja2 import StrictUndefined, Template

if TYPE_CHECKING:
    from arbo.task import Task

__all__ = ["SEARCH_MODE_GUIDANCE", "instruction", "task_prompt"]

_DIR = Path(__file__).resolve().parent
_FRONT_MATTER_RE = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)

#: The steering prompt of the schedule. Its two values differ only in the mode named beneath it.
SEARCH_MODE_GUIDANCE = (_DIR / "search_mode_guidance.txt").read_text(encoding="utf-8").strip()


def task_prompt(task: Task, *, num_candidates: int, max_samples: int, max_attempts: int) -> str:
    """The task prompt: ``task_prompt.txt`` with the task and the budgets of the search in its slots."""
    template = Template((_DIR / "task_prompt.txt").read_text(encoding="utf-8"), undefined=StrictUndefined)
    return template.render(
        task_id=task.name,
        task_description=task.description.strip(),
        N_max=num_candidates,
        max_samples=max_samples,
        max_attempts=max_attempts,
        reward_contract=task.contract.strip(),
        acceptance_key=task.metric.key,
        metric_kind=task.metric.description,
        metric_range=task.metric.range,
        aggregation=task.metric.aggregation,
    )


def instruction(*, task_prompt: str, search_mode: str, max_turns: int) -> tuple[str, str]:
    """The system prompt and the first user message of an attempt in ``search_mode``."""
    match = _FRONT_MATTER_RE.match((_DIR / "instruction.md").read_text(encoding="utf-8").lstrip())
    front_matter = yaml.safe_load(match.group(1))
    context = {
        "task_specific_prompt": task_prompt,
        "search_mode": search_mode,
        "search_mode_guidance": SEARCH_MODE_GUIDANCE,
        "max_turns": max_turns,
        # A turn by which the first write is due. Without a stated deadline, reading the
        # workspace can take the whole turn budget.
        "write_by_turn": max(3, max_turns // 3),
    }
    system_prompt = Template(match.group(2).strip()).render(**context)
    initial_message = Template(str(front_matter["initial_message"]).strip()).render(**context)
    return system_prompt, initial_message
