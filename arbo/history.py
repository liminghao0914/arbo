"""The history of one search: its run directory and the git repository that holds its candidates.

Layout of ``<home>/search/<run id>/``::

    code_package/                    the seed repository
        env.py, <further task files>     the task, read-only
        candidates/iteration_<k>/        the candidates of attempt k, iteration_000 the seed reward
        analysis.md                      the agent's notes, overwritten each attempt
    observations.jsonl               one record per attempt: its candidates' results, its steps
    evaluations.jsonl, evaluated/    every candidate handed to the backend: its result, its source
    events.jsonl                     every event of the search
    schedule_state.json
    session/                         the agent's session, with its workspace

In the paper's terms ``observations.jsonl`` holds the observations, and the belief is
``analysis.md`` together with the git lineage. A search starts with no observations and one
bootstrap commit on ``main``: the task, the seed reward and the headings of the notes.

Every attempt the workspace gets a fresh copy of the seed repository, with a copy of the
observations at ``.arbo_history/observations.jsonl``. The agent commits there, on a branch of
its choice, and the host makes no commits of its own. After the attempt the host fetches the
agent's branches back into the seed, so the lineage of all attempts accumulates in one
repository. The observations are the host's alone: the agent reads a copy, and nothing it does
to the copy reaches the next attempt.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .task import ENV_FILE

if TYPE_CHECKING:
    from .backend import TrainResult
    from .task import Task

#: Where the agent's copy of the code package sits in its workspace. The task prompt names it.
STAGED_PACKAGE = "shared/input_assets/code_package"

_SEED_REWARD = "candidates/iteration_000/reward1.py"
_NOTES = "analysis.md"
_OBSERVATIONS = ".arbo_history/observations.jsonl"
# What `git add -A` leaves out of the agent's commits: its copy of the observations, Python's caches.
_GIT_EXCLUDE = ".arbo_history/\n__pycache__/\n*.pyc\n"
_REWARD_RE = re.compile(r"reward(\d+)\.py")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """The JSON objects of a JSON-lines file. Missing files and broken lines are skipped."""
    rows: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").split("\n")  # a record may hold other line breaks
    except OSError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _notes_template(metric_key: str) -> str:
    return (
        "# Analysis log\n\n"
        "The agent overwrites this file every attempt, in order:\n\n"
        "## 1. Last attempt\n(what the previous round's candidates did — which ran to "
        "completion, per-term diagnostics, failure tracebacks, the acceptance metric "
        f"`{metric_key}`)\n\n"
        "## 2. Full history\n(the trajectory across all attempts — which directions pay off, "
        "which terms saturate or fight, the elite candidates)\n\n"
        "## 3. This round\n(how many candidates N and why, and what each one tries)\n"
    )


def package_files(task: Task) -> dict[str, str]:
    """The files of the code package a search starts from: the task's files, the seed reward
    and the headings of the agent's notes. A Python file among them that does not compile
    raises ``SyntaxError``."""
    files = {ENV_FILE: task.env, **task.files, _SEED_REWARD: task.seed_reward,
             _NOTES: _notes_template(task.metric.key)}
    for name, text in files.items():
        if name.endswith(".py"):
            compile(text, name, "exec", dont_inherit=True)
    return files


def candidate_record(result: TrainResult) -> dict[str, Any]:
    """What the observations hold of one candidate's result (see :mod:`arbo.backend`)."""
    series = {**result.curves, **{f"rew_{term}": curve for term, curve in result.terms.items()}}
    metrics: dict[str, float] = {}
    for name, curve in series.items():
        if curve:
            metrics.update({f"{name}_max": max(curve), f"{name}_mean": sum(curve) / len(curve),
                            f"{name}_min": min(curve), f"{name}_final": curve[-1]})
    metrics.update(result.metrics)
    return {"score": result.score, "metrics": metrics, "series": series, "error": result.error,
            "train_log": result.log}


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, encoding="utf-8",
                          errors="replace")


class History:
    """The files of one search under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.package_dir = self.root / "code_package"
        self.observations_path = self.root / "observations.jsonl"
        self.evaluations_path = self.root / "evaluations.jsonl"
        self.evaluated_dir = self.root / "evaluated"
        self.events_path = self.root / "events.jsonl"
        self.schedule_path = self.root / "schedule_state.json"
        self.workspace = self.root / "session" / "workspace"

    def init(self, task: Task) -> None:
        """Create the seed repository and the empty observations, unless the search has them
        already: a resumed search keeps the history it has grown."""
        if self.package_dir.exists():
            return
        for name, text in package_files(task).items():
            path = self.package_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.observations_path.touch()
        _git(self.package_dir, "init")
        # The branch protocol of the search mode guidance starts from `main`, whatever git's default is.
        _git(self.package_dir, "symbolic-ref", "HEAD", "refs/heads/main")
        _git(self.package_dir, "config", "user.name", "Arbo Search")
        _git(self.package_dir, "config", "user.email", "arbo@local.invalid")
        exclude = self.package_dir / ".git" / "info" / "exclude"
        exclude.parent.mkdir(exist_ok=True)
        exclude.write_text(_GIT_EXCLUDE, encoding="utf-8")
        _git(self.package_dir, "add", "-A")
        _git(self.package_dir, "commit", "-m", "arbo: bootstrap fixed code_package seed")

    # ---- the agent's copy ------------------------------------------------------
    def stage(self) -> Path:
        """Stage the code package for an attempt: a fresh copy of the seed repository in the
        workspace, with a copy of the observations so far. Returns the copy."""
        package = self.workspace / STAGED_PACKAGE
        shutil.rmtree(package, ignore_errors=True)
        shutil.copytree(self.package_dir, package)
        observations = package / _OBSERVATIONS
        observations.parent.mkdir(exist_ok=True)
        shutil.copyfile(self.observations_path, observations)
        return package

    def committed(self, package: Path, folder: str) -> list[tuple[str, str]]:
        """The candidates the agent committed in ``folder`` of its copy, as ``(file, source)``
        in index order: every ``reward<i>.py`` at the tip of the branch it ended on.

        Empty when it ended on a detached HEAD, since only branches reach the seed repository.
        """
        if _git(package, "symbolic-ref", "-q", "HEAD", check=False).returncode:
            return []
        listed = _git(package, "ls-tree", "--name-only", "HEAD", f"{folder}/", check=False).stdout.split()
        rewards = {int(match.group(1)): match.group(0)
                   for match in (_REWARD_RE.fullmatch(Path(path).name) for path in listed) if match}
        return [(f"{Path(folder).name}/{name}", _git(package, "show", f"HEAD:{folder}/{name}").stdout)
                for _, name in sorted(rewards.items())]

    def integrate(self, package: Path) -> None:
        """Fetch every branch of the agent's copy into the seed repository, and leave the seed
        on the branch the agent ended on, so the next copy starts from it."""
        branch = _git(package, "symbolic-ref", "--short", "HEAD").stdout.strip()
        # The seed's HEAD is detached so the fetch can move every branch, the checked-out one too.
        _git(self.package_dir, "checkout", "-f", "--detach")
        _git(self.package_dir, "fetch", "--no-tags", str(package), "+refs/heads/*:refs/heads/*")
        _git(self.package_dir, "checkout", "-f", branch)

    # ---- observations ----------------------------------------------------------
    def append_observation(self, record: dict[str, Any]) -> None:
        """Append the record of one attempt."""
        with self.observations_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def spent(self) -> tuple[int, int]:
        """The attempts on record, and the samples they spent: one per candidate handed to the backend."""
        rows = read_jsonl(self.observations_path)
        return len(rows), sum(len(row["raw"]["candidates"]) for row in rows)

    # ---- events ----------------------------------------------------------------
    def log_event(self, event: dict[str, Any]) -> None:
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    # ---- evaluations -----------------------------------------------------------
    def evaluations(self) -> list[dict[str, Any]]:
        """Every candidate handed to the backend so far, as ``{"file", "sha", "seed",
        "cached_from", "result"}``."""
        return read_jsonl(self.evaluations_path)

    def record_evaluation(self, file: str, source: str, *, sha: str, seed: int, cached_from: str,
                          result: TrainResult) -> None:
        """Log one evaluated candidate and keep its source, so the best reward is recoverable
        from the run directory alone."""
        kept = self.evaluated_dir / file
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(source, encoding="utf-8")
        with self.evaluations_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"file": file, "sha": sha, "seed": seed, "time": time.time(),
                                 "cached_from": cached_from, "result": result.to_dict()}) + "\n")

    def best(self) -> dict[str, Any] | None:
        """The evaluation with the highest score, the earliest one on a tie."""
        scored = [row for row in self.evaluations() if row["result"]["score"] is not None]
        return max(scored, key=lambda row: row["result"]["score"], default=None)
