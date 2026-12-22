"""Runs the agent's shell commands inside a bubblewrap sandbox.

A command sees the system directories read-only, its session directory read-write and a
private ``/tmp``. It has no network, no GPU and no view of other processes, and nothing else
of the host exists for it: not the simulator, not the training backend, not other runs.
There is no unsandboxed mode.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
from typing import Any

_MAX_OUTPUT_CHARS = 10000
_SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/etc")
_PATH = "/usr/local/bin:/usr/bin:/bin:/sandbox"


def _system_argv() -> list[str]:
    """Fresh namespaces (no network, private PIDs), a minimal ``/dev`` and the system, read-only."""
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--proc", "/proc", "--dev", "/dev",
            "--symlink", "/usr/bin/python3", "/sandbox/python"]  # `python`, where the system has only python3
    for path in _SYSTEM_DIRS:
        if os.path.exists(path):
            argv += ["--ro-bind", path, path]
    return argv


def check_sandbox() -> None:
    """Raise when this machine cannot run the sandbox."""
    if shutil.which("bwrap") is None or subprocess.run([*_system_argv(), "true"], capture_output=True).returncode:
        raise RuntimeError(
            "the agent's shell runs only inside a bubblewrap sandbox: install bubblewrap (bwrap) "
            "on a Linux host that allows unprivileged user namespaces"
        )


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _clip(raw: bytes) -> str:
    text = (raw or b"").decode("utf-8", errors="replace").strip()
    if len(text) > _MAX_OUTPUT_CHARS:
        return text[:_MAX_OUTPUT_CHARS] + "\n... (output truncated)"
    return text


def run_command(command: str, *, timeout: int, cwd: str, session_dir: str) -> dict[str, Any]:
    """Run ``command`` with ``sh -c`` in ``cwd`` and return its stdout, stderr and exit code.

    ``session_dir`` is the one host directory the command can read and write. Raises
    ``TimeoutError`` when the command runs longer than ``timeout`` seconds.
    """
    tmp_dir = os.path.join(session_dir, ".sandbox_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    # The session directory is bound after /tmp, so a session under /tmp stays visible.
    argv = [*_system_argv(), "--bind", tmp_dir, "/tmp", "--bind", session_dir, session_dir,
            "--chdir", cwd, "sh", "-c", command]

    # stdin is /dev/null, so a command that falls back to reading stdin sees EOF instead of
    # blocking. The command gets its own session, so a timeout kills the whole process
    # group: a grandchild that still holds the stdout pipe would keep communicate() waiting.
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env={"PATH": _PATH, "HOME": session_dir}, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        raise TimeoutError(f"Command timed out after {timeout}s: {command}") from None

    result: dict[str, Any] = {"stdout": _clip(stdout), "stderr": _clip(stderr),
                              "exit_code": int(proc.returncode), "command": command}
    if proc.returncode != 0:
        result["error_info"] = f"Command exited with code {proc.returncode}"
    return result
