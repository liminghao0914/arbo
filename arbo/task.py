"""A task: the environment the agent reads, the objective, and the fixed acceptance metric.

A task is a directory::

    my_task/
      task.yaml        the task description (keys below)
      env.py           the environment, staged read-only into the agent's workspace
      seed_reward.py   the reward the search starts from, usually a zero reward
      backend.py       optional: the training backend, named by `backend:` in task.yaml

``env.py`` is what the agent reads to learn the task. It should hold, or document exactly,
everything a reward may consume (names, shapes, units), the point where the reward enters
the environment, and how the acceptance metric is computed. The backend trains with the same
environment, so the two must agree.

``task.yaml``::

    name: reach_target                # identifier; names runs and the backend's task
    description: >                    # the objective, in the task's own words
      ...
    contract: >                       # what a candidate file must define: the function, its
      ...                             # arguments, its return value, and what makes it fail
    metric:
      key: success_rate               # the acceptance metric the search maximizes
      description: ...                # what the number is
      range: ...                      # the values it takes, and whether it may be negative
      aggregation: ...                # how a training run is reduced to the score
    backend: backend.py:MyBackend     # optional: default backend (see arbo.backend)

One optional key, ``files``, lists further read-only references in the task directory. Every
other key fills one slot of the task prompt, and nothing else goes into it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

__all__ = ["MetricSpec", "Task"]

ENV_FILE = "env.py"
SEED_FILE = "seed_reward.py"
TASK_FILE = "task.yaml"

_TASK_KEYS = {"name", "description", "contract", "metric", "backend", "files"}


@dataclass(frozen=True)
class MetricSpec:
    """The fixed acceptance metric: what the backend reports and how to read it.

    The search maximizes this metric and nothing else. It is fixed by the task, computed by
    the backend, and never editable by the agent.

    Args:
        key: the metric's name. A lower-is-better quantity is reported negated.
        description: what the number is, in one phrase (``"success rate"``,
            ``"negated tracking error"``).
        range: the range it can take, including whether it may be negative or unbounded.
        aggregation: how a training run is reduced to the reported score, as a noun phrase
            (``"maximum over training"``, ``"mean over the last ten evaluations"``).
    """

    key: str
    description: str
    range: str
    aggregation: str

    def __post_init__(self) -> None:
        for name in ("key", "description", "range", "aggregation"):
            if not str(getattr(self, name) or "").strip():
                raise ValueError(f"metric.{name} must be non-empty")


@dataclass(frozen=True)
class Task:
    """One reward-design task. Load it from a directory with :meth:`load`, or build it in code.

    Args:
        name: identifier. Names the run and is the ``task`` field of an HTTP training request.
        description: the objective, in the task's own words.
        contract: what a candidate file must define.
        metric: the fixed acceptance metric.
        env: the source of ``env.py``.
        seed_reward: the source of the reward the search starts from. It must satisfy the
            contract and run. Give a neutral one (a zero reward): a strong seed is a prior.
        files: further read-only references, ``{relative path: source}``.
        backend: default backend spec (a URL or ``file.py:Class``), used when none is passed.
        root: the task directory, when loaded from one. Relative backend paths resolve here.
    """

    name: str
    description: str
    contract: str
    metric: MetricSpec
    env: str
    seed_reward: str
    files: Mapping[str, str] = field(default_factory=dict)
    backend: str = ""
    root: Path | None = None

    def __post_init__(self) -> None:
        for name in ("name", "description", "contract", "env", "seed_reward"):
            if not str(getattr(self, name) or "").strip():
                raise ValueError(f"task {name!r} must be non-empty")
        if not isinstance(self.metric, MetricSpec):
            raise TypeError("metric must be an arbo.MetricSpec")
        for rel in self.files:
            path = Path(str(rel))
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"files must be relative paths inside the task directory: {rel!r}")
            if str(rel) == ENV_FILE:
                raise ValueError(f"files must not contain {ENV_FILE}; pass its source as env")
            if path.parts and path.parts[0] == "candidates":
                raise ValueError(f"files must not write into candidates/: {rel!r}")

    @classmethod
    def load(cls, path: Path | str) -> Task:
        """Load a task directory (or its ``task.yaml``)."""
        path = Path(path).expanduser().resolve()
        root, spec_path = (path.parent, path) if path.is_file() else (path, path / TASK_FILE)
        if not spec_path.is_file():
            raise FileNotFoundError(f"no {TASK_FILE} in {root}")
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
        if not isinstance(spec, dict):
            raise ValueError(f"{spec_path} must be a mapping")
        unknown = set(spec) - _TASK_KEYS
        if unknown:
            raise ValueError(f"{spec_path}: unknown keys {sorted(unknown)}; expected some of {sorted(_TASK_KEYS)}")
        metric = spec.get("metric")
        metric_keys = {f.name for f in fields(MetricSpec)}
        if not isinstance(metric, dict) or set(metric) != metric_keys:
            raise ValueError(f"{spec_path}: `metric` must be a mapping with exactly {', '.join(sorted(metric_keys))}")

        def _read(rel: str) -> str:
            file = root / rel
            if not file.is_file():
                raise FileNotFoundError(f"{spec_path}: file not found: {file}")
            return file.read_text(encoding="utf-8")

        return cls(
            name=str(spec.get("name") or "").strip(),
            description=str(spec.get("description") or ""),
            contract=str(spec.get("contract") or ""),
            metric=MetricSpec(**{k: str(v or "") for k, v in metric.items()}),
            env=_read(ENV_FILE),
            seed_reward=_read(SEED_FILE),
            files={str(rel): _read(str(rel)) for rel in spec.get("files") or []},
            backend=str(spec.get("backend") or ""),
            root=root,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metric": self.metric.key,
            "root": str(self.root) if self.root else "",
            "backend": self.backend,
        }
