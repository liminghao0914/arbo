"""The training backend: trains a policy on one candidate reward and scores it.

The search never trains anything itself. Each round it hands the candidates the agent
committed to a :class:`Backend`, which trains one policy per candidate under the task's fixed
training configuration and returns a :class:`TrainResult`. That is the oracle of the paper:
the acceptance score, the per-term reward curves, and the traceback when a candidate fails.

There are two ways to provide one.

* In Python: subclass :class:`Backend` and implement :meth:`Backend.train`.
* Over HTTP: run a server that speaks the protocol below and pass its URL. :class:`HTTPBackend`
  is the client, and :func:`serve` (``arbo serve``) puts any Python backend behind one, so a
  simulator can train on a GPU machine while the agent runs elsewhere.

HTTP protocol
-------------
::

    GET  /health      -> {"ok": true}
    GET  /tasks       -> {"tasks": ["<task name>", ...]}
    POST /train       {"task": "<task name>", "reward": "<candidate source>", "seed": 0}
                      -> {"job_id": "<id>"}
    GET  /jobs/<id>   -> {"job_id": "<id>", "status": "queued" | "running" | "succeeded" | "failed",
                          "result": {<TrainResult keys>}}        # result only once finished

``status`` is ``failed`` when the candidate did not produce a score, and ``result.error`` then
holds its traceback.

Result keys
-----------
A :class:`TrainResult` serializes to these keys, over HTTP and in ``evaluations.jsonl``:

``score``    the task's acceptance metric for the trained policy, higher is better. ``null``
             when the candidate failed.
``terms``    ``{term: [value, ...]}``, the curve over training of every term in the dict the
             candidate's reward returns.
``curves``   ``{name: [value, ...]}``, any other curve over training. The task prompt explains
             two names to the agent: ``reward`` is the candidate's total reward as the
             learner received it, and the metric key of the task (``task.metric.key``) is the
             acceptance metric over training.
``metrics``  ``{name: value}``, any other scalar.
``error``    the traceback when the candidate failed, else empty.
``log``      the tail of the training log.

The search turns each result into the record the agent reads in ``observations.jsonl``:
``score``, ``metrics`` (the scalars plus ``<curve>_{max,mean,min,final}`` for every curve and
``rew_<term>_{max,mean,min,final}`` for every term), ``series`` (the curves themselves, terms
as ``rew_<term>``), ``error`` and ``train_log``.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

if TYPE_CHECKING:
    from .task import Task

__all__ = ["Backend", "HTTPBackend", "TrainResult", "load_backend", "serve"]


def _finite_list(values: Any) -> list[float]:
    out: list[float] = []
    for v in values or []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


@dataclass
class TrainResult:
    """What a backend reports for one candidate. See the module docstring for each key."""

    score: float | None = None
    terms: dict[str, list[float]] = field(default_factory=dict)
    curves: dict[str, list[float]] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    error: str = ""
    log: str = ""

    def __post_init__(self) -> None:
        if self.score is not None:
            score = float(self.score)
            if math.isfinite(score):
                self.score = score
            else:
                self.error = (self.error + "\n" if self.error else "") + f"score is not finite: {score!r}"
                self.score = None
        self.terms = {str(k): _finite_list(v) for k, v in dict(self.terms or {}).items()}
        self.curves = {str(k): _finite_list(v) for k, v in dict(self.curves or {}).items()}
        metrics: dict[str, float] = {}
        for k, v in dict(self.metrics or {}).items():
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                metrics[str(k)] = f
        self.metrics = metrics
        self.error = str(self.error or "")
        self.log = str(self.log or "")

    @property
    def ok(self) -> bool:
        """True when the candidate produced a score."""
        return self.score is not None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TrainResult:
        data = dict(data or {})
        return cls(**{k: data[k] for k in ("score", "terms", "curves", "metrics", "error", "log") if k in data})

    @classmethod
    def failure(cls, error: str, log: str = "") -> TrainResult:
        return cls(error=error, log=log)


class Backend(ABC):
    """Trains a policy on a candidate reward under the task's fixed configuration and scores it.

    Implement :meth:`train`. It receives the candidate's source exactly as the agent wrote it
    and is responsible for putting it into the environment (``env.py`` documents the seam),
    training, and computing the task's acceptance metric. A candidate is model-written code:
    run it in a separate process with a timeout, and report its exception as
    ``TrainResult(error=...)`` rather than raising. An exception that does escape is caught and
    recorded as that candidate's failure.

    A search trains every candidate at one seed, 0 by default. Other seeds are for retraining
    a selected reward (:func:`arbo.retrain`).
    """

    #: How many candidates :meth:`train_many` trains at once. ``None`` trains a whole round at once.
    max_parallel: int | None = None

    @abstractmethod
    def train(self, task: Task, reward: str, *, seed: int = 0) -> TrainResult:
        """Train on ``reward`` (the candidate's source) and return its result."""

    def train_many(
        self,
        task: Task,
        rewards: list[str],
        *,
        seed: int = 0,
        on_done: Callable[[int, TrainResult], None] | None = None,
    ) -> list[TrainResult]:
        """Train every reward of one round. The default runs :meth:`train` on threads."""

        def _one(index: int) -> TrainResult:
            result = self._train(task, rewards[index], seed)
            if on_done is not None:
                on_done(index, result)
            return result

        workers = max(1, min(len(rewards), self.max_parallel or len(rewards)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_one, range(len(rewards))))

    def _train(self, task: Task, reward: str, seed: int) -> TrainResult:
        """:meth:`train`, with an exception or a wrong return type recorded as the candidate's failure."""
        try:
            result = self.train(task, reward, seed=seed)
            if not isinstance(result, TrainResult):
                raise TypeError(f"{type(self).__name__}.train returned {type(result).__name__}, not TrainResult")
        except Exception:  # a failed candidate is data, not a crash
            result = TrainResult.failure(traceback.format_exc())
        return result

    def describe(self) -> str:
        return type(self).__name__


# --------------------------------------------------------------------------- HTTP client
class HTTPBackend(Backend):
    """Client for a training server that speaks the protocol in the module docstring."""

    def __init__(
        self,
        url: str,
        *,
        poll_seconds: float = 5.0,
        timeout: float | None = None,
        request_timeout: float = 30.0,
        max_parallel: int | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.poll_seconds = float(poll_seconds)
        self.timeout = timeout
        self.request_timeout = float(request_timeout)
        self.max_parallel = max_parallel

    def describe(self) -> str:
        return self.url

    def _json(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.url + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
            return json.loads(resp.read().decode() or "{}")

    def train(self, task: Task, reward: str, *, seed: int = 0) -> TrainResult:
        try:
            request = {"task": task.name, "reward": reward, "seed": int(seed)}
            job_id = str(self._json("POST", "/train", request)["job_id"])
        except (OSError, ValueError, KeyError) as exc:
            return TrainResult.failure(f"submit to the training server failed: {type(exc).__name__}: {exc}")
        start = time.monotonic()
        errors = 0
        while True:
            try:
                job = self._json("GET", f"/jobs/{job_id}")
                errors = 0
            except (OSError, ValueError) as exc:
                errors += 1
                if errors >= 10:
                    return TrainResult.failure(f"lost job {job_id}: {type(exc).__name__}: {exc}")
                job = {}
            status = str(job.get("status") or "")
            if status in ("succeeded", "failed"):
                result = TrainResult.from_dict(job.get("result"))
                if status == "failed" and not result.error:
                    result.error = f"job {job_id} failed without an error message"
                if status == "failed":
                    result.score = None
                return result
            if self.timeout is not None and time.monotonic() - start > self.timeout:
                return TrainResult.failure(f"job {job_id} did not finish within {self.timeout:.0f}s")
            time.sleep(self.poll_seconds)


# --------------------------------------------------------------------------- HTTP server
def serve(
    backend: Backend,
    tasks: dict[str, Task],
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    block: bool = True,
) -> ThreadingHTTPServer:
    """Serve ``backend`` over the HTTP protocol for the given tasks (``{task.name: task}``).

    Jobs run on a pool of ``backend.max_parallel`` threads (64 when ``None``). With
    ``block=False`` the server runs on a daemon thread and is returned.
    """
    jobs: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=backend.max_parallel or 64)

    def _run(job_id: str, task: Task, reward: str, seed: int) -> None:
        with lock:
            jobs[job_id]["status"] = "running"
        result = backend._train(task, reward, seed)
        with lock:
            jobs[job_id].update(status="succeeded" if result.ok else "failed", result=result.to_dict())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def _send(self, obj: dict, code: int = 200) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = urlparse(self.path).path.rstrip("/")
            if path == "/health":
                return self._send({"ok": True})
            if path == "/tasks":
                return self._send({"tasks": sorted(tasks)})
            parts = path.split("/")
            if len(parts) == 3 and parts[1] == "jobs":
                with lock:
                    job = dict(jobs.get(parts[2]) or {})
                if not job:
                    return self._send({"error": f"unknown job {parts[2]}"}, 404)
                return self._send(job)
            return self._send({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if urlparse(self.path).path.rstrip("/") != "/train":
                return self._send({"error": "not found"}, 404)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                task = tasks[str(body["task"])]
                reward = str(body["reward"])
                seed = int(body.get("seed") or 0)
            except KeyError as exc:
                return self._send({"error": f"unknown task or missing field: {exc}"}, 400)
            except (TypeError, ValueError) as exc:
                return self._send({"error": f"bad request: {exc}"}, 400)
            job_id = uuid.uuid4().hex[:12]
            with lock:
                jobs[job_id] = {"job_id": job_id, "status": "queued", "task": task.name, "seed": seed}
            pool.submit(_run, job_id, task, reward, seed)
            return self._send({"job_id": job_id})

    server = ThreadingHTTPServer((host, int(port)), Handler)
    if block:
        try:
            server.serve_forever()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    else:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# --------------------------------------------------------------------------- loading
def load_backend(spec: str | Backend, *, base_dir: Path | str | None = None) -> Backend:
    """Resolve a backend spec.

    ``http://host:port`` gives an :class:`HTTPBackend`. ``path/to/file.py:ClassName`` and
    ``package.module:ClassName`` import the class and instantiate it with no arguments; a
    relative file path is resolved against ``base_dir`` (the task directory).
    """
    if isinstance(spec, Backend):
        return spec
    text = str(spec or "").strip()
    if not text:
        raise ValueError("no backend given: pass one, or set `backend:` in task.yaml")
    if text.startswith(("http://", "https://")):
        return HTTPBackend(text)
    target, sep, attr = text.rpartition(":")
    if not sep or not target or not attr:
        raise ValueError(f"backend spec must be a URL, 'file.py:Class' or 'module:Class', got {text!r}")
    if target.endswith(".py"):
        path = Path(target).expanduser()
        if not path.is_absolute() and base_dir is not None:
            path = Path(base_dir) / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"backend file not found: {path}")
        name = f"arbo_backend_{path.stem}_{abs(hash(str(path))) % 10**8}"
        module_spec = importlib.util.spec_from_file_location(name, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"cannot import backend file {path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        # The backend may import its siblings, at load time or later while training.
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    cls = getattr(module, attr, None)
    if cls is None:
        raise AttributeError(f"{target} defines no {attr!r}")
    backend = cls() if isinstance(cls, type) else cls
    if not isinstance(backend, Backend):
        raise TypeError(f"{text} is not an arbo.Backend")
    return backend
