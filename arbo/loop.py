"""The optimization loop, Algorithm 1 of the paper.

Each attempt the schedule names a mode, the agent runs once on a copy of the code package and
commits a batch of candidates, the backend trains them, and the outcome is appended to the
observations the next attempt reads. The search stops once the sample budget is spent.
"""

from __future__ import annotations

import hashlib
import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent import AttemptFailed, check_sandbox, run_attempt
from .backend import Backend, TrainResult
from .config import LLMConfig
from .history import History, candidate_record
from .prompts import task_prompt
from .schedule import Schedule, ScheduleParams
from .task import Task

#: The defaults of a search: Nmax, the sample budget, an upper bound on the attempts, the
#: tool-calling turns of the agent in one attempt, and the training seed of every candidate.
#: Other seeds are for retraining a selected reward.
NUM_CANDIDATES = 8
MAX_SAMPLES = 128
MAX_ATTEMPTS = 50
MAX_TURNS = 40
SEED = 0
#: The reward on record for an attempt that produced no score. Never accepted.
FAILED_ATTEMPT_REWARD = -1.0e9

#: Receives ``(phase, payload)`` for every event of the loop.
ProgressFn = Callable[[str, dict[str, Any]], None]


@dataclass
class LoopResult:
    stopped: str               # "sample_budget" or "max_attempts"
    attempts: int              # attempts on record, those before a resume included
    samples: int               # candidates handed to the backend, likewise
    schedule: ScheduleParams   # the schedule the search ran under


class SearchLoop:
    """Searches for a reward for ``task``, training every candidate on ``backend``.

    State goes under ``run_dir`` (see :mod:`arbo.history`), and a ``run_dir`` that has state
    is resumed. The search stops once ``max_samples`` candidates have been handed to the
    backend, or after ``max_attempts`` attempts. ``num_candidates`` is Nmax, the cap on the
    candidates of one attempt: the agent chooses N in ``[1, Nmax]`` and files beyond the cap
    are dropped. The agent has ``max_turns`` tool-calling turns per attempt, and every
    candidate is trained at ``seed``.
    """

    def __init__(
        self,
        task: Task,
        backend: Backend,
        llm: LLMConfig,
        *,
        run_dir: Path,
        num_candidates: int = NUM_CANDIDATES,
        max_samples: int = MAX_SAMPLES,
        max_attempts: int = MAX_ATTEMPTS,
        max_turns: int = MAX_TURNS,
        seed: int = SEED,
        schedule: ScheduleParams | None = None,
        on_progress: ProgressFn | None = None,
    ) -> None:
        if min(max_attempts, max_samples, max_turns) < 1:
            raise ValueError("max_attempts, max_samples and max_turns must be >= 1")
        check_sandbox()
        self._task = task
        self._backend = backend
        self._llm = llm
        self._cap = max(1, int(num_candidates))
        self._max_samples = int(max_samples)
        self._max_attempts = int(max_attempts)
        self._max_turns = int(max_turns)
        self._seed = int(seed)
        self._schedule_params = schedule or ScheduleParams()
        self._on_progress = on_progress
        self._task_prompt = task_prompt(task, num_candidates=self._cap, max_samples=self._max_samples,
                                        max_attempts=self._max_attempts)
        self.history = History(run_dir)
        self.history.init(task)
        # A candidate whose source repeats one that succeeded at this seed is not retrained.
        self._trained: dict[str, tuple[str, TrainResult]] = {}
        for row in self.history.evaluations():
            result = TrainResult.from_dict(row["result"])
            if row["seed"] == self._seed and not row["cached_from"] and result.ok:
                self._trained.setdefault(row["sha"], (row["file"], result))

    def run(self) -> LoopResult:
        schedule = Schedule.load(self.history.schedule_path, params=self._schedule_params)
        attempts, samples = self.history.spent()
        while samples < self._max_samples and attempts < self._max_attempts:
            attempts += 1
            samples += self._attempt(attempts, schedule)
        stopped = "sample_budget" if samples >= self._max_samples else "max_attempts"
        self._emit("stop", {"reason": stopped})
        return LoopResult(stopped, attempts, samples, schedule.params)

    def _attempt(self, idx: int, schedule: Schedule) -> int:
        """Run attempt ``idx``, append its record to the observations, and return the samples it spent."""
        mode = schedule.decide()
        # The record keeps the steps of the attempt, the agent's tool calls among them and its
        # free-text replies left out, for the later attempts to read.
        events: list[dict[str, Any]] = []

        def progress(phase: str, detail: str = "", **more: Any) -> None:
            timestamp = self._emit(phase, {"attempt": idx, "detail": detail, **more})
            if phase != "agent:content":
                events.append({"timestamp": timestamp, "phase": phase, "attempt_idx": idx, "detail": detail})

        progress("attempt:start", mode.reason, mode=mode.mode)

        folder = f"candidates/iteration_{idx:03d}"
        package = self.history.stage()
        candidates: list[tuple[str, str]] = []
        results: list[TrainResult] = []
        score, accepted, error = None, False, None
        try:
            run_attempt(
                llm=self._llm,
                workspace=self.history.workspace,
                # The instruction file does not name the folder, so the task prompt does.
                task_prompt=(f"{self._task_prompt}\n\nThis attempt's candidate folder is `{folder}` in "
                             "the staged code package."),
                search_mode=mode.mode,
                max_turns=self._max_turns,
                candidate_folder=folder,
                on_progress=progress,
            )
            candidates = self.history.committed(package, folder)[: self._cap]
            if not candidates:
                raise AttemptFailed(f"the agent committed no candidate in {folder}")
        except AttemptFailed as failure:
            # An attempt that left nothing to evaluate is no evidence about the search, so it
            # costs neither exploit patience nor a round of an explore burst.
            error = str(failure)
        else:
            results = self._evaluate(candidates, progress)
            # The agent committed on a branch of its choice in its copy. Fetching its branches
            # into the seed repository is what makes the next attempt start from them.
            self.history.integrate(package)
            score = max((result.score for result in results if result.ok), default=None)
            accepted = schedule.observe(reward=FAILED_ATTEMPT_REWARD if score is None else score,
                                        success=score is not None)
            schedule.save(self.history.schedule_path)
            error = None if score is not None else "every candidate failed"

        decision = "accepted" if accepted else "error" if error else "rejected"
        self.history.append_observation({
            "mode": mode.mode,
            "decision": decision,
            "reward": FAILED_ATTEMPT_REWARD if score is None else score,
            "raw": {"candidates": [{"file": file, **candidate_record(result)}
                                   for (file, _), result in zip(candidates, results)]},
            "events": events,
        })
        self._emit("attempt:end", {"attempt": idx, "decision": decision, "score": score, "best": schedule.best,
                                   "error": error})
        return len(results)

    def _evaluate(self, candidates: list[tuple[str, str]], progress: Callable[[str, str], None]) -> list[TrainResult]:
        """Train the candidates of one attempt, ``(file, source)`` each, and return their results.

        Every candidate handed to the backend costs one sample, a failed one included. A
        candidate whose source repeats an earlier successful one gets the earlier result and
        still costs a sample.
        """
        shas = [hashlib.sha256(source.strip().encode("utf-8")).hexdigest() for _, source in candidates]
        first: dict[str, int] = {}  # sha -> the index in this attempt that trains it
        for i, sha in enumerate(shas):
            if sha not in self._trained:
                first.setdefault(sha, i)
        fresh = list(first.values())
        done = itertools.count(1)

        def on_done(_index: int, _result: TrainResult) -> None:
            progress("train", f"{next(done)}/{len(fresh)} candidates trained")

        repeats = len(candidates) - len(fresh)
        note = f" ({repeats} repeat earlier ones and reuse their results)" if repeats else ""
        progress("train", f"training {len(fresh)} of {len(candidates)} candidates{note}")
        trained = dict(zip(fresh, self._backend.train_many(self._task, [candidates[i][1] for i in fresh],
                                                           seed=self._seed, on_done=on_done)))

        results: list[TrainResult] = []
        for i, (file, source) in enumerate(candidates):
            cached_from = ""
            if i in trained:
                result = trained[i]
                if result.ok:
                    self._trained[shas[i]] = (file, result)
            elif shas[i] in self._trained:
                cached_from, result = self._trained[shas[i]]
            else:  # a repeat, within this attempt, of a candidate that failed
                result = trained[first[shas[i]]]
            self.history.record_evaluation(file, source, sha=shas[i], seed=self._seed, cached_from=cached_from,
                                           result=result)
            results.append(result)
        return results

    def _emit(self, phase: str, payload: dict[str, Any]) -> float:
        """Append an event to the event log, pass it to the progress callback, and return its timestamp."""
        timestamp = time.time()
        self.history.log_event({"timestamp": timestamp, "phase": phase, "payload": payload})
        if self._on_progress is not None:
            try:
                self._on_progress(phase, payload)
            except Exception:  # a faulty callback must not end a search
                pass
        return timestamp
