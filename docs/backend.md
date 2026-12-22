# Writing a backend

A backend trains one policy per candidate reward under the task's fixed configuration and returns its score. It is the oracle of the paper. The search never trains anything itself.

## In Python

```python
from arbo import Backend, TrainResult

class MyBackend(Backend):
    max_parallel = 8     # candidates train_many trains at once; None trains a whole round at once

    def train(self, task, reward: str, *, seed: int = 0) -> TrainResult:
        ...
```

- `task` is the `arbo.Task`: `task.name`, `task.root` (the task directory), `task.env` (the source of `env.py`).
- `reward` is the candidate's source exactly as the agent wrote it. Putting it into the environment is the backend's job.
- `seed` is the seed of the search, 0 by default. `arbo retrain` passes other seeds.
- Train each candidate in a separate process with a timeout. Report a failure as `TrainResult(score=None, error=<traceback>)`. An exception that escapes `train` is recorded as that candidate's failure.
- Override `train_many(task, rewards, seed=..., on_done=...)` when the backend trains a batch better than one call per candidate. The default runs `train` on `max_parallel` threads.

A backend that trains each candidate in its own interpreter, with `train.py` a script of yours that loads the reward file, trains, and prints the result keys as JSON on its last line:

```python
import json, subprocess, sys, tempfile
from pathlib import Path
from arbo import Backend, TrainResult

class SubprocessBackend(Backend):
    max_parallel = 8

    def train(self, task, reward, *, seed=0):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reward.py"
            path.write_text(reward)
            try:
                proc = subprocess.run([sys.executable, str(task.root / "train.py"), str(path), str(seed)],
                                      capture_output=True, text=True, timeout=3600)
            except subprocess.TimeoutExpired:
                return TrainResult.failure("training did not finish within 3600 s")
        try:
            return TrainResult.from_dict(json.loads(proc.stdout.strip().splitlines()[-1]))
        except (IndexError, ValueError):
            return TrainResult.failure(f"no result (exit {proc.returncode})", log=proc.stderr[-4000:])
```

[examples/shadow_hand_over/backend.py](../examples/shadow_hand_over/backend.py) is a complete backend of this kind. It trains in Isaac Gym, which needs an older Python than ARBO does.

## Result keys

`TrainResult` has six fields, and the same keys are used over HTTP and in `evaluations.jsonl`.

| Key | Type | What it is |
|---|---|---|
| `score` | float or null | The task's acceptance metric for the trained policy, higher is better. `null` when the candidate failed. |
| `terms` | `{term: [float]}` | Each term of the dict the candidate returns, over training. |
| `curves` | `{name: [float]}` | Other curves over training. `reward` is the candidate's total reward as the learner received it, and `<metric.key>` the acceptance metric during training. Any other name is passed through. |
| `metrics` | `{name: float}` | Any other scalar. |
| `error` | str | The traceback when the candidate failed. |
| `log` | str | The tail of the training log. |

Non-finite values are dropped, and a non-finite score is a failure.

## What the agent reads

The search turns each result into one record in `observations.jsonl`, which is the observations of the paper. The agent reads a copy of that file at `.arbo_history/observations.jsonl` in its code package.

| Record key | From |
|---|---|
| `file` | `iteration_<k>/reward<i>.py` |
| `score` | `score` |
| `metrics` | `metrics`, plus `<name>_max`, `_mean`, `_min`, `_final` of every curve and `rew_<term>_max` ... `_final` of every term |
| `series` | the curves themselves, the terms as `rew_<term>` |
| `error`, `train_log` | `error`, `log` |

Every candidate handed to the backend costs one sample, a failed one too. A candidate whose source repeats an earlier successful one is not retrained. It gets the earlier result and still costs a sample, and `cached_from` in `evaluations.jsonl` names the original.

## Over HTTP

`arbo serve <task dir> [<task dir> ...] --port 8000` serves a Python backend, and `--backend http://host:8000` points a search at it. Any server that speaks the protocol below works.

| Request | Response |
|---|---|
| `GET /health` | `{"ok": true}` |
| `GET /tasks` | `{"tasks": ["<task name>", ...]}` |
| `POST /train` with `{"task": "<task name>", "reward": "<candidate source>", "seed": 0}` | `{"job_id": "<id>"}` |
| `GET /jobs/<id>` | `{"job_id": "<id>", "status": "queued" \| "running" \| "succeeded" \| "failed", "result": {<result keys>}}`, with `result` once finished |

`status` is `failed` when the candidate produced no score, and `result.error` holds its traceback. The client polls every 5 seconds (`HTTPBackend(url, poll_seconds=..., timeout=...)`).
