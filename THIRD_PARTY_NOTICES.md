# Third-party notices

arbo is MIT-licensed (see [LICENSE](LICENSE)). Nothing in this file changes arbo's own license;
each resource keeps its upstream license.

**Nothing is vendored.** Every dependency is installed from PyPI under its own license and is
declared in [pyproject.toml](pyproject.toml).

The example in [examples/shadow_hand_over](examples/shadow_hand_over/) trains a Bi-DexHands task in
Isaac Gym. Its `prepare.py` clones RF-Agent at a pinned commit onto your machine and writes the
environment file from it. Neither the checkout nor that file is part of this repository, and
Isaac Gym is a separate download from NVIDIA. Two files of the example follow upstream code and
say so in their docstrings: `wiring.py` adds the reward call that Eureka (MIT) adds, and
`train.py` follows the training entry point of IsaacGymEnvs (BSD 3-Clause).

## Resources used in the paper

The paper uses the baselines, benchmarks and training algorithms below. None of them is
included in this repository. Anyone reconnecting arbo to them obtains each one from its
upstream and complies with its terms. R⋆ releases no code.

### Baselines

| Resource | License | URL |
|---|---|---|
| Eureka | MIT | https://github.com/eureka-research/Eureka |
| REvolve | Available online | https://github.com/RishiHazra/Revolve |
| RF-Agent | Available online | https://github.com/deng-ai-lab/RF-Agent |
| ShinkaEvolve | Apache 2.0 | https://github.com/SakanaAI/ShinkaEvolve |

### Benchmarks

| Resource | License | URL |
|---|---|---|
| Isaac Gym | BSD 3-Clause | https://github.com/isaac-sim/IsaacGymEnvs |
| Bi-DexHands | Apache 2.0 | https://github.com/PKU-MARL/DexterousHands |
| Grid2Op | MPL 2.0 | https://github.com/Grid2Op/grid2op |
| Isaac Lab | BSD 3-Clause | https://github.com/isaac-sim/IsaacLab |
| RESCO | CC BY-NC-SA 4.0 | https://github.com/Pi-Star-Lab/RESCO |
| SUMO | EPL 2.0 | https://github.com/eclipse-sumo/sumo |

### Training algorithms

| Resource | License | URL |
|---|---|---|
| rl-games | MIT | https://github.com/Denys88/rl_games |
| Stable-Baselines3 | MIT | https://github.com/DLR-RM/stable-baselines3 |
| RSL-RL | BSD 3-Clause | https://github.com/leggedrobotics/rsl_rl |
| PFRL | MIT | https://github.com/pfnet/pfrl |
