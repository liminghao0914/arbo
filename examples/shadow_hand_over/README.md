# ShadowHandOver on Isaac Gym

A complete ARBO task. Two Shadow Hands face each other, and one has to throw an object so that the other catches it. This is ShadowHandOver from [Bi-DexHands](https://github.com/PKU-MARL/DexterousHands). Each candidate reward trains a PPO policy in Isaac Gym, and the acceptance metric is the success rate.

## Files

| File | What it is |
|---|---|
| `task.yaml` | The task: Bi-DexHands' task text, the reward contract and the acceptance metric. |
| `seed_reward.py` | The zero reward the search starts from. |
| `prepare.py` | Fetches the upstream code and writes `env.py`. |
| `wiring.py` | How a reward file is wired into the environment file. |
| `backend.py` | The backend. It wires a candidate into `env.py` and trains it in the Isaac Gym interpreter. |
| `train.py` | The training script the backend runs there. |

`env.py` is the environment the search reads and the backend trains. It is not in this repository. `prepare.py` writes it from the copy of the Bi-DexHands task in [RF-Agent](https://github.com/deng-ai-lab/RF-Agent), which also holds the Isaac Gym task package and the PPO trainer this example uses.

## Setup

You need Linux with an NVIDIA GPU and two Python environments. ARBO runs on Python 3.10 or newer, and Isaac Gym on Python 3.8.

```bash
# 1. clone RF-Agent at a pinned commit into examples/shadow_hand_over/upstream and write env.py
python examples/shadow_hand_over/prepare.py

# 2. the Isaac Gym environment, installed as RF-Agent's README does it
conda create -n isaacgym python=3.8
conda activate isaacgym
tar -xf IsaacGym_Preview_4_Package.tar.gz          # Isaac Gym Preview 4, a download from NVIDIA
pip install -e isaacgym/python
pip install -e examples/shadow_hand_over/upstream
pip install -e examples/shadow_hand_over/upstream/isaacgymenvs
pip install -e examples/shadow_hand_over/upstream/rl_games
conda deactivate

# 3. point the backend at that interpreter
export ISAACGYM_PYTHON=~/miniconda3/envs/isaacgym/bin/python
```

`python examples/shadow_hand_over/prepare.py --upstream <path>` uses an RF-Agent checkout you already have.

## Run

```bash
BIDEX_ITERATIONS=20 arbo check examples/shadow_hand_over   # 20 PPO iterations of the zero reward, under a minute
arbo check examples/shadow_hand_over                       # the full 3000 iterations
arbo run examples/shadow_hand_over                         # search
```

The zero reward scores 0. One training of 3000 iterations takes roughly half an hour alone on one GPU and about 4 GB of its memory.

## Settings

The backend reads its settings from the environment.

| Variable | Default | What it sets |
|---|---|---|
| `ISAACGYM_PYTHON` | required | The interpreter that has `isaacgym`, `isaacgymenvs` and `rl_games`. |
| `BIDEX_GPUS` | `0` | The GPUs to train on, for example `0,1`. |
| `BIDEX_JOBS_PER_GPU` | `2` | Trainings that share one GPU. The two together set how many candidates of a round train at once. |
| `BIDEX_ITERATIONS` | `3000` | PPO iterations per candidate. Keep it fixed within a search. |
| `BIDEX_NUM_ENVS` | upstream's 2048 | Parallel environments. |
| `BIDEX_TIMEOUT` | `10800` | Seconds after which a training is stopped and reported as failed. |

Each training keeps its files in `.arbo/train/shadow_hand_over/<job>/` (under `$ARBO_HOME` when set): the candidate, the composed task file, the log, the result, and upstream's `runs/` folder with the checkpoints and the tensorboard events.

## Training on another machine

```bash
arbo serve examples/shadow_hand_over --host 0.0.0.0 --port 8000              # on the GPU machine
arbo run examples/shadow_hand_over --backend http://<gpu-host>:8000         # where the search runs
```

Both machines need `env.py`. Only the GPU machine needs Isaac Gym.

## How a candidate is trained

A candidate file defines one TorchScript function `compute_reward(...)`. `wiring.py` pastes it under the environment code in `env.py` and rewrites the call in the environment's `compute_reward` method so that each argument is read from the attribute of the same name. This is how upstream trains a reward, and the header of `env.py` describes it for the search.

`train.py` follows upstream's `isaacgymenvs/train_with_seed.py`. It loads the composed task from the job folder instead of a file inside the `isaacgymenvs` package, so trainings of the same task can run side by side. The score is the maximum of `consecutive_successes` over the PPO iterations. The curves returned to the search are `consecutive_successes`, `reward` (the candidate's total reward), `gt_reward` (a fixed dense reward the policy never receives) and one curve per term the candidate returns.
