"""Fixtures: a toy task with an instant backend and a scripted LLM. No GPU, no API key."""

from pathlib import Path

import pytest
from mock_llm import MockLLM

import arbo
from arbo.agent import check_sandbox


@pytest.fixture
def task() -> arbo.Task:
    return arbo.Task.load(Path(__file__).parent / "toy")


@pytest.fixture(scope="session")
def sandbox() -> None:
    """Skips a test where the agent's shell cannot run: it needs bubblewrap on Linux."""
    try:
        check_sandbox()
    except RuntimeError as exc:
        pytest.skip(str(exc))


@pytest.fixture
def llm(tmp_path):
    """The scripted LLM, with ``llm.config`` the backbone config that points at it."""
    mock = MockLLM()
    mock.config = tmp_path / "mock.yaml"
    mock.config.write_text(f"model: mock\napi_key: mock\nbase_url: {mock.url}\ntemperature: 0.7\nmax_tokens: 8192\n")
    yield mock
    mock.close()
