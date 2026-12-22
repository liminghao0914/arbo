"""How a reward file enters the Bi-DexHands environment file.

Upstream trains a reward by pasting it under the environment code and calling it from the
environment's ``compute_reward`` method, with each argument read from the attribute of the same
name. ``wire`` does this once, to make ``env.py`` from the upstream file and the seed reward.
``swap_reward`` does it for every candidate, starting from ``env.py``.

The three lines ``wire`` adds to the method are the ones Eureka writes there
(https://github.com/eureka-research/Eureka, MIT), so the result is the file upstream would train.
"""

from __future__ import annotations

import ast
import re

# Every reward gets these imports, so a candidate that leaves some of them out still loads.
IMPORTS = "import math\nimport torch\nfrom torch import Tensor\nfrom typing import Any, Dict, List, Optional, Tuple"
_SECTION = f"\n\n\n{IMPORTS}\n\n"  # what separates the environment code from the reward under it

_CLASS = re.compile(r"class (\w+)\(VecTask\)")
_METHOD = re.compile(r"^([ \t]*)def compute_reward\(self, actions\):[ \t]*\n", re.M)
_CALL = re.compile(r"(self\.rew_buf\[:\], self\.rew_dict = )compute_reward\(.*\)")


def _call(reward: str) -> str:
    """The call of the reward's ``compute_reward``, each argument read from ``self.<name>``."""
    for node in ast.parse(reward).body:
        if isinstance(node, ast.FunctionDef) and node.name == "compute_reward":
            return "compute_reward(" + ", ".join(f"self.{arg.arg}" for arg in node.args.args) + ")"
    raise ValueError("the reward file defines no top-level compute_reward")


def _body(reward: str) -> str:
    lines = reward.strip().splitlines()
    return "\n".join(line for line in lines if not line.strip().startswith("from __future__")) + "\n"


def wire(upstream: str, reward: str) -> str:
    """Turn the upstream environment file into ``env.py``, with ``reward`` as its reward."""
    # Upstream's task config is named after the class with this suffix.
    env = _CLASS.sub(r"class \1GPT(VecTask)", upstream, count=1)
    method = _METHOD.search(env)
    if method is None:
        raise ValueError("no `def compute_reward(self, actions):` in the environment file")
    indent = method.group(1) + "    "
    seam = (
        f"{indent}self.rew_buf[:], self.rew_dict = {_call(reward)}\n"
        f"{indent}self.extras['gpt_reward'] = self.rew_buf.mean()\n"
        f"{indent}for rew_state in self.rew_dict: self.extras[rew_state] = self.rew_dict[rew_state].mean()\n"
    )
    env = env[: method.end()] + seam + env[method.end():]
    return env.rstrip() + _SECTION + _body(reward)


def swap_reward(env: str, reward: str) -> str:
    """Return ``env.py`` with ``reward`` in place of the reward it holds."""
    call = _call(reward)
    head, section, _ = env.rpartition(_SECTION)
    head, wired = _CALL.subn(lambda match: match.group(1) + call, head, count=1)
    if not section or wired != 1:
        raise ValueError("env.py does not have the layout prepare.py writes")
    return head + section + _body(reward)
