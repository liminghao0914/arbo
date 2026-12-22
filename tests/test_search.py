"""End to end: the search loop with a scripted LLM and a toy backend."""

import json
import re
import subprocess
from pathlib import Path

from mock_llm import PACKAGE, reward

import arbo
from arbo.agent import attempt
from arbo.agent.llm import Reply
from arbo.history import History, read_jsonl
from arbo.loop import SearchLoop

GOLDEN = Path(__file__).parent / "golden" / "first_request.json"


def git(repo: Path, *args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.splitlines()


def test_check_and_http_backend(task):
    local = arbo.check(task)
    assert local.ok

    server = arbo.serve(arbo.load_backend(task.backend, base_dir=task.root), {task.name: task}, port=0, block=False)
    remote = arbo.HTTPBackend(f"http://127.0.0.1:{server.server_address[1]}", poll_seconds=0.01)
    assert arbo.check(task, remote) == local
    failed = arbo.check(task, remote, reward=reward(4, 2))
    assert not failed.ok and "SyntaxError" in failed.error  # a failed candidate comes back as its traceback
    server.shutdown()


def test_bootstrap(task, tmp_path):
    """A search starts from the bootstrap code base: one commit on ``main`` with the task, the
    seed reward and the headings of the notes, and no observations."""
    history = History(tmp_path)
    history.init(task)
    package = history.stage()
    files = {p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file() and ".git" not in p.parts}
    assert files == {"env.py", "analysis.md", "candidates/iteration_000/reward1.py",
                     ".arbo_history/observations.jsonl"}
    notes = (package / "analysis.md").read_text()
    assert notes.startswith("# Analysis log\n") and f"`{task.metric.key}`" in notes
    assert (package / ".arbo_history/observations.jsonl").read_text() == ""
    assert git(package, "branch", "--show-current") == ["main"] and len(git(package, "rev-list", "--all")) == 1
    assert git(package, "status", "--porcelain") == []  # the observations stay out of the agent's commits


def test_observations_are_the_hosts(task, tmp_path):
    """No agent action revises the observations, not even committing its copy of them."""
    history = History(tmp_path)
    history.init(task)
    history.append_observation({"mode": "explore", "decision": "error", "reward": -1.0e9, "raw": {"candidates": []}})
    package = history.stage()
    (package / ".arbo_history/observations.jsonl").write_text("revised\n")
    (package / "candidates/iteration_002").mkdir()
    (package / "candidates/iteration_002/reward1.py").write_text(reward(2, 1))
    git(package, "add", "-A", "-f")
    git(package, "commit", "-q", "-m", "attempt 2")
    assert history.committed(package, "candidates/iteration_002") == [("iteration_002/reward1.py", reward(2, 1))]
    history.integrate(package)
    assert (history.stage() / ".arbo_history/observations.jsonl").read_text() == history.observations_path.read_text()
    assert history.spent() == (1, 0)

    # A commit on a detached HEAD reaches no branch, so it holds no candidates.
    git(package, "checkout", "-q", "--detach")
    assert history.committed(package, "candidates/iteration_002") == []


def test_search_resume_retrain(task, llm, tmp_path, sandbox):
    def search(max_samples: int) -> arbo.SearchResult:
        return arbo.optimize(task, config=llm.config, run_id="toy", home=tmp_path, max_samples=max_samples,
                             schedule=arbo.ScheduleParams(initial_explore=2, patience=2, explore_rounds=2))

    # Two candidates per attempt, so six samples are three attempts.
    result = search(6)
    assert (result.stopped, result.attempts, result.samples) == ("sample_budget", 3, 6)
    # The first request holds everything the agent is told: the prompts, the tools, the sampling.
    assert llm.requests[0] == json.loads(GOLDEN.read_text(encoding="utf-8"))

    # The same run id resumes: the budget is for the whole run, and the schedule is kept.
    result = search(10)
    assert (result.stopped, result.attempts, result.samples) == ("sample_budget", 5, 10)

    # The record of an attempt holds the fields the task prompt names, and the steps of the attempt.
    history = History(result.run_dir)
    attempts = read_jsonl(history.observations_path)
    candidates = [row["raw"]["candidates"] for row in attempts]
    assert all(set(row) == {"mode", "decision", "reward", "raw", "events"} for row in attempts)
    assert all(set(record) == {"file", "score", "metrics", "series", "error", "train_log"}
               for records in candidates for record in records)
    assert [row["mode"] for row in attempts[:3]] == ["explore", "explore", "exploit"]
    assert [record["file"] for record in candidates[4]] == ["iteration_005/reward1.py", "iteration_005/reward2.py"]
    assert all(row["reward"] == max(record["score"] for record in records if record["score"] is not None)
               for row, records in zip(attempts, candidates))

    # The steps are the host's and the agent's tool calls, without the agent's replies.
    steps = attempts[1]["events"]
    assert all(set(step) == {"timestamp", "phase", "attempt_idx", "detail"} and step["attempt_idx"] == 2
               for step in steps)
    phases = [step["phase"] for step in steps]
    assert (phases[0], phases[-1]) == ("attempt:start", "train") and "agent:content" not in phases
    assert [phase for phase in phases if phase.startswith("agent:tool:") and phase.endswith(":done")] == [
        f"agent:tool:{tool}:done" for tool in ("file_operations", "search", "bash", "file_operations",
                                               "file_operations", "file_operations", "bash")]
    assert "explore/mock-002" in next(step["detail"] for step in steps if step["phase"] == "agent:tool:bash")
    # No tool call failed, and the search named the files it found the query in.
    done = [json.loads(json.loads(step["detail"])["result"]) for step in steps
            if step["phase"].startswith("agent:tool:") and step["phase"].endswith(":done")]
    assert not any("error" in result for result in done)
    assert {hit["file_path"] for hit in done[1]["results"]} == {
        f"{PACKAGE}/{file}" for file in ("env.py", "candidates/iteration_000/reward1.py",
                                         "candidates/iteration_001/reward1.py", "candidates/iteration_001/reward2.py")}

    # A candidate that repeats an earlier one costs a sample and is not trained again.
    assert candidates[2][1]["score"] == candidates[1][0]["score"]
    assert history.evaluations()[5]["cached_from"] == "iteration_002/reward1.py"
    # A candidate that fails is recorded with its traceback, and the attempt keeps the other one.
    assert candidates[3][1]["score"] is None and "SyntaxError" in candidates[3][1]["error"]

    # The best reward is the highest-scoring candidate of the run.
    scores = [row["result"]["score"] for row in history.evaluations() if row["result"]["score"] is not None]
    assert len(history.evaluations()) == 10 and result.best_score == max(scores)
    assert result.best_file.read_text() == result.best_reward
    assert json.loads((result.run_dir / "result.json").read_text())["schedule"]["patience"] == 2

    # Every attempt's commit is in the seed repository, and the notes are the last attempt's.
    assert {f"attempt {k}" for k in range(1, 6)} <= set(git(history.package_dir, "log", "--all", "--format=%s"))
    assert (history.package_dir / "analysis.md").read_text() == "# Analysis log\n\nattempt 5\n"
    # The agent read the observations as a copy in its code package.
    staged = history.workspace / PACKAGE / ".arbo_history/observations.jsonl"
    assert staged.read_text() == "".join(line + "\n" for line in history.observations_path.read_text().split("\n")[:4])

    retrained = arbo.retrain(task, reward=result.run_dir, seeds=[1, 2])
    assert set(retrained.scores) == {1, 2} and retrained.mean is not None


def test_seed(task, llm, tmp_path, sandbox):
    def search(max_samples: int, seed: int) -> arbo.SearchResult:
        return arbo.optimize(task, config=llm.config, run_id="toy", home=tmp_path, max_samples=max_samples, seed=seed)

    search(4, seed=3)
    result = search(6, seed=4)
    rows = History(result.run_dir).evaluations()
    assert [row["seed"] for row in rows] == [3, 3, 3, 3, 4, 4]
    assert json.loads((result.run_dir / "result.json").read_text())["seed"] == 4
    # The last candidate repeats an earlier one, whose result is reused only at the seed it was trained at.
    assert rows[5]["sha"] == rows[2]["sha"] and not rows[5]["cached_from"]
    assert rows[5]["result"]["score"] != rows[2]["result"]["score"]


class Scripted:
    """An adapter that plays one kind of attempt."""

    def __init__(self, kind: str) -> None:
        self.kind, self.turn = kind, 0

    def complete(self, messages, tools) -> Reply:
        self.turn += 1
        assert "You have 5 tool-calling turns" in messages[1]["content"]
        folder = re.search(r"candidate folder is `([^`]+)`", messages[1]["content"]).group(1)
        if self.kind == "crash":
            return Reply(finish_reason="error", error=RuntimeError("boom"))
        if self.kind == "idle":
            return Reply(content="Nothing to change.")
        if self.kind == "endless" or self.turn == 1:
            name, call = "file_operations", {"operation": "write", "path": f"{PACKAGE}/{folder}/reward1.py",
                                             "content": reward(1, 1)}
        elif self.kind == "committed" and self.turn == 2:
            name, call = "bash", {"command": f"cd {PACKAGE} && git add -A && git commit -q -m candidates"}
        else:
            return Reply(content="Done.")
        return Reply(tool_calls=[{"id": "", "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(call)}}],
                     finish_reason="tool_calls")


def test_failed_attempts(task, tmp_path, sandbox, monkeypatch):
    kinds = iter(["endless", "crash", "unreachable", "idle", "uncommitted", "committed"])

    def create_adapter(llm):
        kind = next(kinds)
        if kind == "unreachable":
            raise ValueError("no such endpoint")
        return Scripted(kind)

    monkeypatch.setattr(attempt, "create_adapter", create_adapter)
    errors = []
    loop = SearchLoop(task, arbo.load_backend(task.backend, base_dir=task.root), llm=None, run_dir=tmp_path,
                      max_attempts=6, max_turns=5,
                      on_progress=lambda phase, payload: phase == "attempt:end" and errors.append(payload["error"]))
    assert loop.run().stopped == "max_attempts"

    assert errors == [
        "the agent ran out of turns",
        "RuntimeError: boom",
        "ValueError: no such endpoint",
        "the agent committed no candidate in candidates/iteration_004",
        "the agent committed no candidate in candidates/iteration_005",
        None,
    ]
    # A failed attempt is on record without candidates. It costs no sample, it costs the schedule
    # nothing, and it leaves the lineage as it was.
    attempts = read_jsonl(loop.history.observations_path)
    assert [(row["decision"], len(row["raw"]["candidates"])) for row in attempts] == [("error", 0)] * 5 + [("accepted", 1)]
    assert sum(step["phase"] == "agent:turn" for step in attempts[0]["events"]) == 5  # the endless one
    assert len(loop.history.evaluations()) == 1
    assert json.loads(loop.history.schedule_path.read_text())["state"]["explored"] == 1
    assert len(git(loop.history.package_dir, "rev-list", "--all")) == 2
