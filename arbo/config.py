"""The backbone config: which LLM endpoint the agent calls and how it samples.

A config is one flat YAML file (``arbo/configs/minimax_m2.7.yaml``). It holds the backbone
and nothing else. ``${VAR}`` in a value is replaced by that environment variable.
"""

from __future__ import annotations

import os
import re
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

__all__ = ["DEFAULT_CONFIG", "LLMConfig", "load_config", "resolve_config"]

#: The config used when none is given: MiniMax-M2.7, the backbone of the paper's main results.
DEFAULT_CONFIG = "minimax_m2.7"

_CONFIGS = Path(__file__).resolve().parent / "configs"
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class LLMConfig:
    """One backbone, served by any OpenAI-compatible ``/v1/chat/completions`` endpoint."""

    model: str
    api_key: str
    base_url: str
    temperature: float
    max_tokens: int
    streaming: bool = False
    timeout_s: float = 300.0
    # Optional request fields. ``extra_body`` is forwarded verbatim, for gateways that need a
    # non-standard flag (DashScope wants ``enable_thinking: false`` on non-streaming qwen3 calls).
    frequency_penalty: float | None = None
    extra_body: dict | None = None


def resolve_config(config: str | Path) -> Path:
    """A backbone config: a path, or the name of one that ships with arbo (``minimax_m2.7``)."""
    path = Path(config).expanduser()
    if path.is_file():
        return path.resolve()
    shipped = _CONFIGS / f"{config}.yaml"
    if shipped.is_file():
        return shipped
    names = sorted(p.stem for p in _CONFIGS.glob("*.yaml"))
    raise FileNotFoundError(f"backbone config not found: {config} (a path, or one of {names})")


def _load_env() -> None:
    """Load ``.env`` from the working directory. Variables already in the environment win."""
    env_file = Path.cwd() / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.split("#")[0].strip().strip('"'))


def load_config(path: str | Path) -> LLMConfig:
    """Read a backbone config. Unknown keys, missing keys and unset variables are errors."""
    path = Path(path)
    _load_env()

    def _env(match: re.Match) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise ValueError(f"{path}: environment variable {name} is not set")
        return os.environ[name]

    data: Any = yaml.safe_load(_ENV_RE.sub(_env, path.read_text(encoding="utf-8"))) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a backbone config is a mapping of keys to values")
    known = {f.name: f for f in fields(LLMConfig)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {unknown}; a backbone config takes {sorted(known)}")
    missing = sorted(name for name, f in known.items() if f.default is MISSING and data.get(name) in (None, ""))
    if missing:
        raise ValueError(f"{path}: missing key(s) {missing}")
    values = dict(data)
    values["model"] = str(values["model"])
    values["api_key"] = str(values["api_key"])
    values["base_url"] = str(values["base_url"])
    values["temperature"] = float(values["temperature"])
    values["max_tokens"] = int(values["max_tokens"])
    if values["max_tokens"] <= 0:
        raise ValueError(f"{path}: max_tokens must be positive")
    if "streaming" in values:
        values["streaming"] = bool(values["streaming"])
    if "timeout_s" in values:
        values["timeout_s"] = float(values["timeout_s"])
    if values.get("frequency_penalty") is not None:
        values["frequency_penalty"] = float(values["frequency_penalty"])
    if values.get("extra_body") is not None and not isinstance(values["extra_body"], dict):
        raise ValueError(f"{path}: extra_body must be a mapping")
    return LLMConfig(**values)
