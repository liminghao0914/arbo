"""Command line: ``arbo check | run | serve | retrain``.

    arbo check   my_task                                  # check the task, train its seed reward, no LLM
    arbo run     my_task --max-samples 128                # search
    arbo serve   my_task --port 8000                      # put the task's backend behind HTTP
    arbo retrain my_task --reward .arbo/search/<run-id>   # the best reward at seeds 1-5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any

from .api import check, optimize, retrain
from .backend import load_backend, serve
from .config import DEFAULT_CONFIG
from .history import candidate_record
from .loop import MAX_ATTEMPTS, MAX_SAMPLES, MAX_TURNS, NUM_CANDIDATES, SEED
from .prompts import task_prompt
from .schedule import ScheduleParams
from .task import Task

_NUMBER_LIST = re.compile(r"\[\s*(-?[\d.eE+-]+(?:,\s*-?[\d.eE+-]+)*)\s*\]")


def _print(obj: Any) -> None:
    """JSON with every list of numbers on one line."""
    text = json.dumps(obj, indent=2, default=str)
    print(_NUMBER_LIST.sub(lambda m: "[" + ", ".join(v.strip() for v in m.group(1).split(",")) + "]", text))


def _progress(event: str, payload: dict) -> None:
    attempt = payload.get("attempt")
    if event == "attempt:start":
        print(f"[attempt {attempt}] {payload['mode']}: {payload['detail']}", flush=True)
    elif event == "train":
        print(f"[attempt {attempt}] {payload['detail']}", flush=True)
    elif event == "attempt:end":
        score, best, error = payload["score"], payload["best"], payload["error"]
        line = f"[attempt {attempt}] score {'-' if score is None else score}"
        line += f", best {best:.4g}" if best is not None else ""
        print(line + (f" ({error.splitlines()[0][:160]})" if error else ""), flush=True)
    elif event == "stop":
        print(f"stopped: {payload['reason']}", flush=True)


def _check(args: argparse.Namespace) -> int:
    if args.show_prompt:
        print(task_prompt(Task.load(args.task), num_candidates=NUM_CANDIDATES, max_samples=MAX_SAMPLES,
                          max_attempts=MAX_ATTEMPTS))
        return 0
    result = check(args.task, args.backend, reward=args.reward, seed=args.seed)
    record = candidate_record(result)
    record["train_log"] = record["train_log"][-2000:]
    _print(record)
    print("OK: the backend scored the reward" if result.ok else "FAILED: the reward got no score", file=sys.stderr)
    return 0 if result.ok else 1


def _run(args: argparse.Namespace) -> int:
    result = optimize(
        args.task,
        args.backend,
        config=args.config,
        run_id=args.run_id,
        num_candidates=args.num_candidates,
        max_samples=args.max_samples,
        max_attempts=args.max_attempts,
        max_turns=args.max_turns,
        seed=args.seed,
        schedule=ScheduleParams(args.initial_explore, args.patience, args.explore_rounds),
        home=args.home,
        on_progress=None if args.quiet else _progress,
    )
    _print(result.to_dict())
    return 0


def _serve(args: argparse.Namespace) -> int:
    tasks = [Task.load(t) for t in args.task]
    backend = load_backend(args.backend or tasks[0].backend, base_dir=tasks[0].root)
    print(f"serving {backend.describe()} for {[t.name for t in tasks]} on http://{args.host}:{args.port}", flush=True)
    serve(backend, {t.name: t for t in tasks}, host=args.host, port=args.port)
    return 0


def _retrain(args: argparse.Namespace) -> int:
    result = retrain(args.task, args.backend, reward=args.reward, seeds=args.seeds)
    _print(result.to_dict())
    return 0 if result.mean is not None else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arbo", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    schedule = ScheduleParams()

    def _task(p: argparse.ArgumentParser, many: bool = False) -> None:
        p.add_argument("task", nargs="+" if many else None, help="task directory (holds task.yaml)")
        p.add_argument("--backend", default=None,
                       help="a URL, file.py:Class or module:Class (default: `backend:` in task.yaml)")

    def _default(p: argparse.ArgumentParser, flag: str, default: int, help: str) -> None:
        p.add_argument(flag, type=int, default=default, help=f"{help} (default {default})")

    p = sub.add_parser("check", help="check a task and train one reward on its backend, without an LLM")
    _task(p)
    p.add_argument("--reward", default=None, help="reward file to train (default: the task's seed reward)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show-prompt", action="store_true", help="print the task prompt the agent reads, and exit")
    p.set_defaults(func=_check)

    p = sub.add_parser("run", help="search for a reward")
    _task(p)
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help=f"backbone config: a path, or one that ships with arbo (default {DEFAULT_CONFIG})")
    p.add_argument("--run-id", default=None, help="name of the run; an existing run id resumes it")
    _default(p, "--num-candidates", NUM_CANDIDATES, "Nmax, the most candidates per round")
    _default(p, "--max-samples", MAX_SAMPLES, "sample budget")
    _default(p, "--max-attempts", MAX_ATTEMPTS, "upper bound on rounds")
    _default(p, "--max-turns", MAX_TURNS, "tool-calling turns of the agent per round")
    _default(p, "--seed", SEED, "training seed of every candidate")
    _default(p, "--initial-explore", schedule.initial_explore, "n0, initial explore rounds")
    _default(p, "--patience", schedule.patience, "mu, rejected exploits before exploring")
    _default(p, "--explore-rounds", schedule.explore_rounds, "nu, length of an explore burst")
    p.add_argument("--home", default=None, help="state directory (default $ARBO_HOME or ./.arbo)")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=_run)

    p = sub.add_parser("serve", help="serve a task's backend over the HTTP protocol")
    _task(p, many=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_serve)

    p = sub.add_parser("retrain", help="train one reward at several seeds")
    _task(p)
    p.add_argument("--reward", required=True, help="reward file, or a run directory (uses its best_reward.py)")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.set_defaults(func=_retrain)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)
