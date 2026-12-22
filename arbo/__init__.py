"""ARBO: sample-efficient reward discovery via agentic black-box optimization.

The public interface::

    import arbo

    task = arbo.Task.load("my_task")                       # task.yaml + env.py + seed_reward.py
    result = arbo.optimize(task, max_samples=128)           # trains on task.yaml's backend
    print(result.best_score, result.best_file)

One module per component of the paper:

* ``task``      the task specification: :class:`Task`, :class:`MetricSpec`.
* ``backend``   the oracle that trains and scores a candidate: :class:`Backend`,
  :class:`TrainResult`, :class:`HTTPBackend`.
* ``schedule``  the exploration schedule n0 / mu / nu: :class:`ScheduleParams`.
* ``history``   the observations and the belief, kept in one run directory.
* ``agent``     the proposal operator: one agent run with its tools, sandbox and backbone.
* ``prompts``   the texts the agent reads.
* ``loop``      the optimization loop.

:func:`optimize`, :func:`check` and :func:`retrain` are the entry points (``api``).
"""

from .api import RetrainResult, SearchResult, check, optimize, retrain
from .backend import Backend, HTTPBackend, TrainResult, load_backend, serve
from .schedule import ScheduleParams
from .task import MetricSpec, Task

__version__ = "0.1.0"

__all__ = [
    "Backend",
    "HTTPBackend",
    "MetricSpec",
    "RetrainResult",
    "ScheduleParams",
    "SearchResult",
    "Task",
    "TrainResult",
    "check",
    "load_backend",
    "optimize",
    "retrain",
    "serve",
]
