"""Fetch the upstream Bi-DexHands code and write env.py.

    python prepare.py                      # clone RF-Agent at the pinned commit into ./upstream
    python prepare.py --upstream <path>    # use a checkout you already have

env.py is upstream's ShadowHandOver environment file with the seed reward wired in (wiring.py),
under a header that documents the reward seam and the acceptance metric. Neither env.py nor the
checkout is tracked in this repository.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from wiring import wire

UPSTREAM = "https://github.com/deng-ai-lab/RF-Agent"
COMMIT = "7e99ca92d95d30eb0c639f240b5bbee0f9fc5c5d"
SOURCE = "RF_Agent/envs/bidex/shadow_hand_over.py"
HERE = Path(__file__).resolve().parent

HEADER = '''"""Bi-DexHands ShadowHandOver with a reward wired in. The backend trains this file.

Written by prepare.py from RF-Agent's RF_Agent/envs/bidex/shadow_hand_over.py.

The reward
    `ShadowHandOverGPT.compute_reward(self, actions)` runs once per simulation step. Its first
    line calls the module-level `compute_reward(...)` at the bottom of this file and keeps the two
    values it returns in `self.rew_buf`, the reward PPO receives, and `self.rew_dict`, the named
    terms. A candidate file replaces that function. Each argument of the candidate's
    `compute_reward` is passed as `self.<argument name>`, so an argument may be any tensor this
    class has assigned by then. `compute_observations` assigns the object, goal and fingertip
    states before every call.

The acceptance metric
    `consecutive_successes` is computed by `compute_success` and does not depend on the reward.
    An environment succeeds when the object is within 0.03 m of the goal position. The flag
    latches for the rest of the episode and the goal is not re-randomized after a success, so the
    metric cannot exceed 1. At each step the environments whose episode ends contribute their
    flag, the others contribute the previous value, and the metric is the mean over environments.
    A candidate's score is the maximum of the metric over the PPO iterations of its training run.

What is logged, once per PPO iteration
    `consecutive_successes`, the metric. `reward`, the mean over environments of the candidate's
    reward (`gpt_reward` in this file). `gt_reward`, the mean of the dense reward that
    `compute_success` computes and the policy never receives. `rew_<term>`, the mean of each term
    the candidate returns.

Training
    PPO from rl_games with upstream's configuration, 2048 environments and episodes of at most
    75 steps, for 3000 iterations unless the backend is told otherwise.
"""
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", help="an RF-Agent checkout to use instead of cloning one")
    args = parser.parse_args()

    upstream = Path(args.upstream).expanduser().resolve() if args.upstream else HERE / "upstream"
    if not upstream.exists():
        if args.upstream:
            sys.exit(f"no checkout at {upstream}")
        subprocess.run(["git", "clone", UPSTREAM, str(upstream)], check=True)
        subprocess.run(["git", "-C", str(upstream), "checkout", "--detach", COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(upstream), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.stdout.strip() != COMMIT:
        print(f"warning: {upstream} is not at {COMMIT}, the commit this example was written against",
              file=sys.stderr)

    source = (upstream / SOURCE).read_text(encoding="utf-8")
    seed = (HERE / "seed_reward.py").read_text(encoding="utf-8")
    (HERE / "env.py").write_text(HEADER + wire(source, seed), encoding="utf-8")
    print(f"wrote {HERE / 'env.py'} from {upstream / SOURCE}")


if __name__ == "__main__":
    main()
