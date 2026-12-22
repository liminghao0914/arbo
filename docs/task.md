# Defining a task

A task is a directory. `arbo check <dir>` checks its files as a search does and trains its seed reward, so run it before the first search.

```
my_task/
  task.yaml        the task description
  env.py           the environment, read-only for the agent
  seed_reward.py   the reward the search starts from
  backend.py       optional: the training backend
```

## task.yaml

| Key | Required | What it is |
|---|---|---|
| `name` | yes | Identifier. It names runs, and an HTTP backend receives it as `task`. |
| `description` | yes | The objective, in the task's own words. |
| `contract` | yes | What a candidate file must define: the function name, its arguments, its return value, what it may import, and what makes it fail. |
| `metric.key` | yes | Name of the acceptance metric. The search maximizes it, so a lower-is-better quantity is reported negated. |
| `metric.description` | yes | What the number is, in one phrase. |
| `metric.range` | yes | The values it takes, including whether it may be negative. |
| `metric.aggregation` | yes | How a training run is reduced to the score, as a noun phrase, e.g. "maximum over training". |
| `backend` | no | The default backend: `backend.py:ClassName`, `package.module:ClassName`, or a URL. `--backend` overrides it. |
| `files` | no | Further read-only files to stage, as paths relative to the task directory. |

Every field is a statement about the task. The task prompt is `arbo/prompts/task_prompt.txt` with `name`, `description`, `contract` and the four `metric` keys in its slots, and `arbo check <dir> --show-prompt` prints it.

## env.py

The agent learns the task from `env.py` alone, so it should hold or document exactly:

- every quantity a reward may consume, with names, shapes and units,
- the point where the reward enters the environment and the arguments it receives,
- how the acceptance metric is computed.

The backend trains with the same environment. Importing `env.py` from the backend keeps the two from drifting apart.

## seed_reward.py

It must satisfy the contract and run. Use a zero reward. A strong seed is a prior handed to the search.

## Candidates

Each round the agent writes up to Nmax files `candidates/iteration_<k>/reward<i>.py` in its workspace and commits them. The backend receives each file's source unchanged. A candidate may return a dict of named terms alongside the reward, and a backend that reports those terms over training (`TrainResult.terms`) gives the agent its per-term diagnostics.
