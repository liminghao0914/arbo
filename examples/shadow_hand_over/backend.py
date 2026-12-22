"""The training backend of the ShadowHandOver example.

One candidate is one PPO run in Isaac Gym. Isaac Gym runs on Python 3.8 and ARBO on 3.10 or
newer, so the run happens in another interpreter: ``train`` puts the candidate into ``env.py``,
starts ``train.py`` there, and reads the result file it leaves behind.

Settings, read from the environment when the backend is created:

    ISAACGYM_PYTHON     the interpreter with isaacgym, isaacgymenvs and rl_games (required)
    BIDEX_GPUS          the GPUs to train on, e.g. "0,1" (default "0")
    BIDEX_JOBS_PER_GPU  trainings that share one GPU (default 2)
    BIDEX_ITERATIONS    PPO iterations per candidate (default 3000)
    BIDEX_NUM_ENVS      parallel environments (default: upstream's 2048)
    BIDEX_TIMEOUT       seconds after which a training is stopped (default 10800)

Each training keeps its files in ``$ARBO_HOME/train/<task name>/<job>/`` (``./.arbo`` without
``ARBO_HOME``): the candidate, the composed task, the log, the result and upstream's ``runs/``
folder with the checkpoints and the tensorboard events.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path

from arbo import Backend, TrainResult
from wiring import swap_reward

_HERE = Path(__file__).resolve().parent
_LOG_TAIL = 120  # lines of the training log a candidate reports


class IsaacGymBackend(Backend):
    def __init__(self) -> None:
        python = os.environ.get("ISAACGYM_PYTHON", "")
        if not python:
            raise RuntimeError("set ISAACGYM_PYTHON to the interpreter that has isaacgym, isaacgymenvs and rl_games")
        self.python = Path(python).expanduser().absolute()
        self.gpus = [g for g in os.environ.get("BIDEX_GPUS", "0").replace(" ", "").split(",") if g]
        self.max_parallel = len(self.gpus) * int(os.environ.get("BIDEX_JOBS_PER_GPU", "2"))
        self.iterations = int(os.environ.get("BIDEX_ITERATIONS", "3000"))
        self.num_envs = int(os.environ.get("BIDEX_NUM_ENVS", "0"))
        self.timeout = float(os.environ.get("BIDEX_TIMEOUT", "10800"))
        self.home = Path(os.environ.get("ARBO_HOME") or Path.cwd() / ".arbo").expanduser().resolve() / "train"
        self._running = {gpu: 0 for gpu in self.gpus}
        self._lock = threading.Lock()

    def describe(self) -> str:
        return f"IsaacGymBackend({self.iterations} PPO iterations, GPUs {','.join(self.gpus)})"

    def train(self, task, reward: str, *, seed: int = 0) -> TrainResult:
        try:
            composed = swap_reward(task.env, reward)
        except (SyntaxError, ValueError):
            return TrainResult.failure(traceback.format_exc())

        job = self.home / task.name / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        job.mkdir(parents=True)
        (job / "reward.py").write_text(reward, encoding="utf-8")
        (job / "task.py").write_text(composed, encoding="utf-8")
        command = [str(self.python), str(_HERE / "train.py"), "task.py", "result.json",
                   "--seed", str(seed), "--iterations", str(self.iterations), "--num-envs", str(self.num_envs)]

        gpu = self._take_gpu()
        try:
            with (job / "train.log").open("w", encoding="utf-8") as log:
                process = subprocess.run(command, cwd=job, env=self._environment(gpu), stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, timeout=self.timeout)
            status = f"training exited with code {process.returncode} and left no result"
        except subprocess.TimeoutExpired:
            status = f"training did not finish within {self.timeout:.0f} s"
        finally:
            self._release_gpu(gpu)

        lines = (job / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()
        log = "\n".join(lines[-_LOG_TAIL:])
        try:
            result = json.loads((job / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A candidate that fails leaves its traceback in the log, and the last one is the cause.
            marks = [i for i, line in enumerate(lines) if line.startswith("Traceback (most recent call last)")]
            return TrainResult.failure("\n".join(lines[marks[-1]:]) if marks else status, log=log)
        return TrainResult(score=result["score"], terms=result["terms"], curves=result["curves"],
                           metrics=result["metrics"], log=log)

    def _environment(self, gpu: str) -> dict[str, str]:
        # What activating the interpreter's environment would set: Isaac Gym builds a small extension
        # with the ninja next to the interpreter, and loads libpython from the interpreter's lib folder.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        env["PATH"] = f"{self.python.parent}:{env.get('PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{self.python.resolve().parent.parent / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
        return env

    def _take_gpu(self) -> str:
        with self._lock:
            gpu = min(self.gpus, key=lambda g: self._running[g])
            self._running[gpu] += 1
            return gpu

    def _release_gpu(self, gpu: str) -> None:
        with self._lock:
            self._running[gpu] -= 1
