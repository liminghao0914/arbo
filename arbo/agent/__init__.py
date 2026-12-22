"""The proposal operator: one run of the reward-design agent, with its tool-calling loop, its
tools, its shell sandbox and its LLM backbone."""

from .attempt import AttemptFailed, run_attempt
from .sandbox import check_sandbox

__all__ = ["AttemptFailed", "check_sandbox", "run_attempt"]
