<div align="center">

# ARBO

**Agentic Reward Black-box Optimization**

Sample-efficient reward search for reinforcement learning, with a search strategy built at run time instead of scripted in advance.

[![CI](https://github.com/liminghao0914/arbo/actions/workflows/ci.yml/badge.svg)](https://github.com/liminghao0914/arbo/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-b31b1b.svg)](#citation)

[Installation](#installation) · [Quickstart](#quickstart) · [Python API](#python-api) · [Configuration](#configuration) · [Documentation](#documentation) · [Citation](#citation)

</div>

ARBO is an open-source framework for reward search in reinforcement learning (RL). It treats reward design as black-box optimization over reward functions, and it builds the search strategy at run time from the evaluation history instead of following a scripted search algorithm.

Every reward candidate costs a full RL training run, so each one has to count. ARBO keeps the whole evaluation history as a persistent workspace. Each round it reads that history, revises its belief about what works and proposes the next batch of reward candidates.

![ARBO framework: the agent queries the history with tools and commits reward candidates, while the oracle owns the observations and the schedule issues the prompt](docs/architecture.png)

## Highlights

- **A search strategy built at run time.** No fixed selection or expansion rule decides which rewards are tried next. The strategy comes from the evaluation history as the search runs, and a schedule only steers it between exploring new rewards and refining the best one.
- **The evaluation history as a workspace.** *Observations* are written by the evaluation oracle and hold every candidate's score, per-term training curves and error traceback. The *belief* is written by the search itself and records its diagnoses and what it intends to try next.
- **Your task, your RL stack.** A task is three files. A backend is one method that trains a policy on a reward and returns its score.
- **Local or remote training.** Serve the backend over HTTP and run the search on another machine.
- **Any OpenAI-compatible LLM backbone.** One small config file holds the model, the endpoint and the sampling settings.
- **Sandboxed execution.** Model-issued shell commands see the workspace and nothing else, with no network and no GPU.
- **Runs you can audit and resume.** Every candidate, its training result and the git lineage of the edits are kept on disk.

ARBO was introduced in the ICLR 2027 paper *Beyond Scripted Search: Sample-Efficient Reward Discovery via Agentic Black-box Optimization*. See [Citation](#citation).

## Installation

ARBO needs Python 3.10 or newer. A search also needs Linux with [bubblewrap](https://github.com/containers/bubblewrap) installed, see [Sandbox](#sandbox).

```bash
git clone https://github.com/liminghao0914/arbo.git && cd arbo
pip install -e .
cp .env.example .env        # then fill in the API key of the backbone you use
```

## Quickstart

The three steps below build a task from scratch. [examples/shadow_hand_over](examples/shadow_hand_over/) is a complete one, a dexterous-manipulation task from Bi-DexHands trained with PPO in Isaac Gym.

### 1. Describe a task

A task is a directory with three files, plus the backend that trains it.

```
my_task/
  task.yaml        the task description
  env.py           the environment, staged read-only into the agent's workspace
  seed_reward.py   the reward the search starts from
  backend.py       the training backend (optional here: it can also be a URL)
```

```yaml
# task.yaml
name: reach_target
description: Design the training reward for a point robot that must reach a target and stop on it.
contract: >-
  Exactly one module-level `def compute_reward(pos, vel, target)` returning `(reward, terms)`: a finite float,
  and a dict of named float terms that are reported back per term. A candidate that raises fails.
metric:
  key: success_rate
  description: fraction of evaluation episodes that end on the target
  range: 0.0 to 1.0
  aggregation: mean over the last ten evaluations
backend: backend.py:MyBackend
```

`env.py` is what the agent learns the task from, so it must show what a reward may consume (names, shapes, units), where the reward enters the environment, and how the acceptance metric is computed. `seed_reward.py` satisfies the contract and teaches nothing.

```python
# seed_reward.py
def compute_reward(pos, vel, target):
    return 0.0, {}
```

The agent writes each round's candidates as `candidates/iteration_<k>/reward<i>.py`. [docs/task.md](docs/task.md) describes every key of `task.yaml`.

### 2. Implement a backend

A backend trains a policy on one candidate under the task's fixed configuration and scores it. Implement one method.

```python
from arbo import Backend, TrainResult

class MyBackend(Backend):
    max_parallel = 8                                  # candidates trained at once

    def train(self, task, reward: str, *, seed: int = 0) -> TrainResult:
        ...                                           # put `reward` into the environment, train, evaluate
        return TrainResult(score=0.73,                # the acceptance metric, None when the candidate failed
                           terms={"distance": [...]}, # each reward term over training
                           curves={"reward": [...]},  # other curves over training
                           error="",                  # the traceback when the candidate failed
                           log="")                    # the tail of the training log
```

Train each candidate in its own process with a timeout, since it is model-written code, and return its exception as `error` instead of raising. A search trains every candidate at one seed, 0 by default. Other seeds are for retraining the selected reward.

To train on another machine, serve the backend over HTTP and pass its URL instead of the class.

```bash
arbo serve my_task --host 0.0.0.0 --port 8000          # on the training machine
arbo run my_task --backend http://<training-host>:8000  # where the agent runs
```

[docs/backend.md](docs/backend.md) gives the HTTP protocol and the key names of every result.

### 3. Check the task, then search

```bash
arbo check my_task                     # check the task and train its seed reward on the backend; no LLM, no key
arbo check my_task --reward good.py    # train any reward file, e.g. one you know should score well
arbo check my_task --show-prompt       # print the task prompt the agent reads
arbo run my_task                       # search with MiniMax-M2.7 (MINIMAX_API_KEY)
```

`arbo check` is worth running before the first search: the seed should score at the bottom of the range and a reward you know is good should score clearly higher, or the search has nothing to optimize. `arbo run` prints one line per round and ends with the best score and the path of the best reward.

## Configuration

| Setting | Default | `arbo run` | `arbo.optimize` |
|---|---|---|---|
| Agent backbone | MiniMax-M2.7, temperature 0.7, max_tokens 8192 | `--config` | `config=` |
| Candidates per round, Nmax (the agent picks N in [1, Nmax]) | 8 | `--num-candidates` | `num_candidates=` |
| Sample budget (every candidate trained is one sample) | 128 | `--max-samples` | `max_samples=` |
| Upper bound on rounds | 50 | `--max-attempts` | `max_attempts=` |
| Tool-calling turns of the agent per round | 40 | `--max-turns` | `max_turns=` |
| Training seed of every candidate | 0 | `--seed` | `seed=` |
| Schedule: initial explore rounds n0, patience mu, explore burst nu | 5 / 20 / 5 | `--initial-explore --patience --explore-rounds` | `schedule=` |

The backbone config is `arbo/configs/minimax_m2.7.yaml`. It holds the model, the endpoint, the API key, the temperature and `max_tokens`, and nothing else. Any OpenAI-compatible endpoint works with a copy of it.

`arbo retrain` defaults to seeds 1 to 5, which are held out as long as the search seed is not one of them.

## Python API

```python
import arbo

task = arbo.Task.load("my_task")
result = arbo.optimize(task, config="minimax_m2.7", max_samples=128)
print(result.best_score, result.best_file)

arbo.check(task)                                                   # train the seed reward, no LLM
arbo.retrain(task, reward=result.best_file, seeds=[1, 2, 3, 4, 5])  # the best reward at held-out seeds
```

## Outputs

State goes under `./.arbo` (or `$ARBO_HOME`), one directory per run. Passing an existing `--run-id` resumes that run.

```
.arbo/search/<run-id>/
  best_reward.py, result.json     the best reward of the run, and its summary
  code_package/                   the git repository the search works on: every candidate with the lineage of the
                                  edits, and the agent's notes in analysis.md
  observations.jsonl              one record per round: every candidate's score, curves and traceback, and the
                                  agent's tool calls
  evaluations.jsonl, evaluated/   every candidate trained: its result, its source
  events.jsonl                    the event log
  session/                        the agent's working copy
```

## Sandbox

The agent's shell runs inside a [bubblewrap](https://github.com/containers/bubblewrap) sandbox, so a search needs Linux with `bwrap` installed. A command sees `/usr`, `/bin`, `/lib` and `/etc` read-only and its own workspace, with no network and no GPU. Keep the simulator out of those system directories, and the agent cannot reach it.

## Documentation

- [docs/task.md](docs/task.md) describes every key of `task.yaml`.
- [docs/backend.md](docs/backend.md) gives the backend interface, the HTTP protocol and the key names of every result.
- [examples/shadow_hand_over](examples/shadow_hand_over/) is a complete task with its backend, Bi-DexHands ShadowHandOver on Isaac Gym.
- [CONTRIBUTING.md](CONTRIBUTING.md) covers the development setup and the checks to run before a pull request.

## Citation

If you use ARBO in your work, please cite the paper.

```bibtex
@inproceedings{li2027beyond,
  title     = {Beyond Scripted Search: Sample-Efficient Reward Discovery via Agentic Black-box Optimization},
  author    = {Li, Minghao and Tan, Rui and Wang, Ruihang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

MIT, see [LICENSE](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the resources the paper uses.
