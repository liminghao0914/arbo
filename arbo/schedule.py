"""The exploration schedule: which mode the next attempt runs in.

The schedule sees only the stream of attempt rewards. From it, it decides whether the next
attempt explores or exploits, and whether an attempt is accepted as the new best. It knows
nothing about git: branching off the incumbent or off the seed is the agent's job, as the
search mode guidance tells it (:data:`arbo.prompts.SEARCH_MODE_GUIDANCE`).

* The first ``initial_explore`` attempts explore, to seed a diverse set of candidates. The
  best of them becomes the first incumbent.
* The schedule then exploits the incumbent. It does not wait for another accepted attempt:
  the best seed usually falls inside the initial window.
* After ``patience`` rejected exploits in a row it explores again, for at most
  ``explore_rounds`` attempts. An accepted probe ends the burst early. Either way the
  schedule returns to exploiting, since a probe that restarts from the seed rarely beats a
  strong incumbent.

The defaults are the paper's configuration: n0 = 5, mu = 20, nu = 5.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

EXPLOIT = "exploit"
EXPLORE = "explore"


@dataclass
class ScheduleParams:
    """The schedule's three numbers (see the module docstring)."""

    initial_explore: int = 5   # n0, the explore rounds a search starts with
    patience: int = 20         # mu, the rejected exploits in a row that trigger exploring
    explore_rounds: int = 5    # nu, the length of an explore burst

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ScheduleParams:
        data = dict(data or {})
        fields = set(cls().to_dict())
        return cls(**{k: v for k, v in data.items() if k in fields})


@dataclass
class ModeDecision:
    """The mode of the next attempt, and why the schedule chose it."""

    mode: str
    reason: str


@dataclass
class ScheduleState:
    mode: str = EXPLORE
    stall: int = 0          # rejected exploits in a row
    explored: int = 0       # explore attempts so far
    reexplore: int = 0      # attempts done in the current explore burst
    seeded: bool = False    # the initial explore rounds are over
    best_reward: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ScheduleState:
        data = dict(data or {})
        fields = set(cls().to_dict())
        return cls(**{k: v for k, v in data.items() if k in fields})


class Schedule:
    """The schedule's state machine. Its state is saved to a JSON file, so a resumed search
    continues where it stopped."""

    def __init__(self, *, params: ScheduleParams | None = None, state: ScheduleState | None = None) -> None:
        self.params = params or ScheduleParams()
        self._state = state or ScheduleState()

    @classmethod
    def load(cls, path: Path, *, params: ScheduleParams | None = None) -> Schedule:
        """The schedule saved at ``path`` with the parameters it was saved with, or a new one
        with ``params`` when there is none: a resumed search keeps its schedule."""
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        loaded_params = (
            ScheduleParams.from_dict(raw.get("params")) if raw.get("params") else (params or ScheduleParams())
        )
        state = ScheduleState.from_dict(raw.get("state")) if raw.get("state") else None
        return cls(params=loaded_params, state=state)

    def save(self, path: Path) -> None:
        payload = {"params": self.params.to_dict(), "state": self._state.to_dict()}
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @property
    def best(self) -> float | None:
        """The incumbent's score, ``None`` until an attempt is accepted."""
        return self._state.best_reward

    def decide(self) -> ModeDecision:
        """The mode of the next attempt."""
        st = self._state
        if st.mode == EXPLORE:
            reason = "explore from a clean bootstrap root, forgetting the incumbent (until an attempt is accepted)"
            return ModeDecision(mode=EXPLORE, reason=reason)
        return ModeDecision(mode=EXPLOIT, reason=f"exploit incumbent (stall {st.stall}/{self.params.patience})")

    def observe(self, *, reward: float, success: bool) -> bool:
        """Record the outcome of an attempt and return whether it is accepted.

        An attempt is accepted when it succeeded and its reward is strictly above the best so far.
        """
        st = self._state
        accepted = success and (st.best_reward is None or reward > st.best_reward)
        if accepted:
            st.best_reward = float(reward)

        if st.mode == EXPLOIT:
            if accepted:
                st.stall = 0
            else:
                st.stall += 1
                if st.stall >= self.params.patience:
                    st.mode, st.stall, st.reexplore = EXPLORE, 0, 0
            return accepted

        st.explored += 1
        if not st.seeded:
            # The initial rounds end once there is an incumbent, whether or not this attempt was accepted.
            if st.explored >= self.params.initial_explore and st.best_reward is not None:
                st.seeded, st.mode, st.stall = True, EXPLOIT, 0
            return accepted
        st.reexplore += 1
        if accepted or st.reexplore >= self.params.explore_rounds:
            st.mode, st.stall, st.reexplore = EXPLOIT, 0, 0
        return accepted
