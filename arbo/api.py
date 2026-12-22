"""The three entry points: :func:`optimize` runs a search, :func:`check` tests a task and its
backend without an LLM, :func:`retrain` scores a reward at further training seeds."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .backend import Backend, TrainResult, load_backend
from .config import DEFAULT_CONFIG, load_config, resolve_config
from .history import package_files
from .loop import MAX_ATTEMPTS, MAX_SAMPLES, MAX_TURNS, NUM_CANDIDATES, SEED, ProgressFn, SearchLoop
from .schedule import ScheduleParams
from .task import Task

__all__ = ["RetrainResult", "SearchResult", "check", "optimize", "retrain"]


@dataclass
class SearchResult:
    """What :func:`optimize` returns. Everything is also on disk under ``run_dir``."""

    run_id: str
    run_dir: Path
    best_score: float | None
    best_reward: str | None   # the source of the best reward
    best_file: Path | None
    samples: int              # candidates trained over the whole run, resumed parts included
    attempts: int             # rounds over the whole run
    stopped: str

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update(run_dir=str(self.run_dir), best_file=str(self.best_file) if self.best_file else None)
        out.pop("best_reward")
        return out


@dataclass
class RetrainResult:
    """One reward retrained at several seeds, ``{seed: TrainResult}``."""

    results: dict[int, TrainResult]

    @property
    def scores(self) -> dict[int, float | None]:
        return {seed: r.score for seed, r in self.results.items()}

    @property
    def mean(self) -> float | None:
        """The mean score, ``None`` when a seed failed."""
        scores = list(self.scores.values())
        return sum(scores) / len(scores) if scores and None not in scores else None

    def to_dict(self) -> dict[str, Any]:
        return {"scores": {str(k): v for k, v in self.scores.items()}, "mean": self.mean,
                "errors": {str(k): r.error for k, r in self.results.items() if r.error}}


def _resolve(task: Task | str | Path, backend: Backend | str | None) -> tuple[Task, Backend]:
    task = task if isinstance(task, Task) else Task.load(task)
    return task, load_backend(backend if backend is not None else task.backend, base_dir=task.root)


def _reward_source(reward: str | Path) -> str:
    """``reward`` as source: a reward file, a run directory (its ``best_reward.py``) or the source itself."""
    if isinstance(reward, Path) or "\n" not in reward:
        path = Path(reward).expanduser()
        if path.is_dir():
            path = path / "best_reward.py"
        if path.is_file() or isinstance(reward, Path):
            return path.read_text(encoding="utf-8")
    return str(reward)


def optimize(
    task: Task | str | Path,
    backend: Backend | str | None = None,
    *,
    config: str | Path = DEFAULT_CONFIG,
    run_id: str | None = None,
    num_candidates: int = NUM_CANDIDATES,
    max_samples: int = MAX_SAMPLES,
    max_attempts: int = MAX_ATTEMPTS,
    max_turns: int = MAX_TURNS,
    seed: int = SEED,
    schedule: ScheduleParams | dict[str, Any] | None = None,
    home: str | Path | None = None,
    on_progress: ProgressFn | None = None,
) -> SearchResult:
    """Search for a reward for ``task``, training every candidate on ``backend``.

    Args:
        task: a :class:`Task`, or the path of a task directory.
        backend: a :class:`Backend`, a URL, or ``file.py:Class``. Defaults to ``task.backend``.
        config: the backbone config, a path or the name of one that ships with arbo.
        run_id: names the run. Passing the id of an existing run resumes it.
        num_candidates: Nmax, the most candidates the agent may write in one round. It
            chooses N in [1, Nmax] each round.
        max_samples: the sample budget. Every candidate handed to the backend is one sample,
            and the search stops once the budget is spent.
        max_attempts: an upper bound on the number of rounds.
        max_turns: the tool-calling turns the agent has in one round.
        seed: the training seed of every candidate.
        schedule: the exploration schedule, n0 / mu / nu (``initial_explore``, ``patience``,
            ``explore_rounds``). Defaults to 5 / 20 / 5. A resumed run keeps the schedule it
            started with.
        home: where state is written (default ``$ARBO_HOME`` or ``./.arbo``).
        on_progress: called with ``(event, payload)`` for every event of the loop.
    """
    task, backend = _resolve(task, backend)
    run_id = run_id or f"{task.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError(f"run_id may only contain letters, digits, '.', '_' and '-': {run_id!r}")
    home = Path(home or os.environ.get("ARBO_HOME") or ".arbo").expanduser().resolve()
    run_dir = home / "search" / run_id
    config_path = resolve_config(config)
    params = schedule if isinstance(schedule, ScheduleParams) else ScheduleParams.from_dict(schedule)

    loop = SearchLoop(task, backend, load_config(config_path), run_dir=run_dir, num_candidates=num_candidates,
                      max_samples=max_samples, max_attempts=max_attempts, max_turns=max_turns, seed=seed,
                      schedule=params, on_progress=on_progress)
    outcome = loop.run()

    best = loop.history.best()
    best_reward = best_file = None
    if best is not None:
        best_reward = (loop.history.evaluated_dir / best["file"]).read_text(encoding="utf-8")
        best_file = run_dir / "best_reward.py"
        best_file.write_text(best_reward, encoding="utf-8")
    result = SearchResult(
        run_id=run_id,
        run_dir=run_dir,
        best_score=best["result"]["score"] if best else None,
        best_reward=best_reward,
        best_file=best_file,
        samples=outcome.samples,
        attempts=outcome.attempts,
        stopped=outcome.stopped,
    )
    payload = {**result.to_dict(), "task": task.to_dict(), "backend": backend.describe(),
               "config": str(config_path), "num_candidates": num_candidates, "max_samples": max_samples,
               "max_attempts": max_attempts, "max_turns": max_turns, "seed": seed,
               "schedule": outcome.schedule.to_dict(),
               "best_source_file": best["file"] if best else None}
    (run_dir / "result.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return result


def check(
    task: Task | str | Path,
    backend: Backend | str | None = None,
    *,
    reward: str | Path | None = None,
    seed: int = 0,
) -> TrainResult:
    """Check the task's files as a search does, then train one reward on ``backend`` and return the result.

    No LLM is involved. ``reward`` defaults to the task's seed reward; pass a path or a source
    to see how the backend scores a reward you know is good or bad.
    """
    task, backend = _resolve(task, backend)
    package_files(task)
    source = _reward_source(reward) if reward is not None else task.seed_reward
    return backend.train_many(task, [source], seed=seed)[0]


def retrain(
    task: Task | str | Path,
    backend: Backend | str | None = None,
    *,
    reward: str | Path,
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
) -> RetrainResult:
    """Train one reward at each of ``seeds`` and return the scores.

    The default seeds are held out from a search at its default seed, 0.
    """
    task, backend = _resolve(task, backend)
    source = _reward_source(reward)
    seeds = sorted(int(seed) for seed in seeds)
    with ThreadPoolExecutor(max_workers=max(1, min(len(seeds), backend.max_parallel or len(seeds)))) as pool:
        results = pool.map(lambda seed: backend.train_many(task, [source], seed=seed)[0], seeds)
        return RetrainResult(dict(zip(seeds, results)))
