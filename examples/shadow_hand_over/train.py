"""Train one composed ShadowHandOver task with upstream's PPO setup and write the result as JSON.

This runs in the Isaac Gym interpreter (Python 3.8), not in the one ARBO runs in. backend.py
starts it once per candidate:

    python train.py <task file> <result file> --seed 0 --iterations 3000

It follows upstream's ``isaacgymenvs/train_with_seed.py`` step by step, which is IsaacGymEnvs'
``train.py`` (Copyright (c) 2018-2023, NVIDIA Corporation, BSD 3-Clause) with the seed passed on
to rl_games. Two things differ. The task class comes from ``<task file>`` instead of a file
written into the isaacgymenvs package, so trainings of the same task can run side by side. And
every scalar the environment logs is kept in memory as well as in tensorboard, and written to
``<result file>`` at the end.
"""

import argparse
import importlib.util
import json
import os
import sys

import isaacgym  # noqa: F401  Isaac Gym has to be imported before torch

import isaacgymenvs
from hydra import compose, initialize_config_dir
from isaacgymenvs.train import preprocess_train_config
from isaacgymenvs.utils.reformat import omegaconf_to_dict
from isaacgymenvs.utils.rlgames_utils import RLGPUAlgoObserver, RLGPUEnv
from isaacgymenvs.utils.utils import set_seed
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner

TASK = "ShadowHandOverGPT"  # upstream's task config, which selects the train config ShadowHandOverGPTPPO
MODULE = "isaacgymenvs.tasks.shadow_hand_overgpt"  # where upstream looks that task's class up
METRIC = "consecutive_successes"  # the acceptance metric, logged by the environment
REWARD = "gpt_reward"  # the candidate's total reward, logged by the seam in env.py
REFERENCE = "gt_reward"  # the fixed dense reward of compute_success, which the policy never receives

PACKAGE = os.path.dirname(os.path.abspath(isaacgymenvs.__file__))


class Recorder(RLGPUAlgoObserver):
    """Keeps every scalar the environment logs, once per PPO iteration, as tensorboard gets it."""

    def __init__(self):
        super().__init__()
        self.curves = {}

    def after_print_stats(self, frame, epoch_num, total_time):
        for name, value in self.direct_info.items():
            self.curves.setdefault(name, []).append(float(value))
        super().after_print_stats(frame, epoch_num, total_time)


def load_task(task_file):
    """Import the composed task under the module name upstream resolves the task class from."""
    spec = importlib.util.spec_from_file_location(MODULE, task_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE] = module
    spec.loader.exec_module(module)  # compiles the candidate under TorchScript, and raises if it cannot
    # The environment finds its assets relative to its own file, so it has to sit in the package.
    module.__file__ = os.path.join(PACKAGE, "tasks", "shadow_hand_overgpt.py")


def train(seed, iterations, num_envs):
    overrides = ["task=" + TASK, "seed=%d" % seed, "max_iterations=%d" % iterations,
                 "headless=True", "force_render=False", "capture_video=False", "wandb_activate=False"]
    if num_envs:
        overrides.append("num_envs=%d" % num_envs)
    with initialize_config_dir(config_dir=os.path.join(PACKAGE, "cfg")):
        cfg = compose(config_name="config", overrides=overrides)

    cfg.seed = set_seed(cfg.seed, torch_deterministic=cfg.torch_deterministic)
    cfg.train.params.config.multi_gpu = cfg.multi_gpu

    def create_env(**kwargs):
        return isaacgymenvs.make(cfg.seed, cfg.task_name, cfg.task.env.numEnvs, cfg.sim_device, cfg.rl_device,
                                 cfg.graphics_device_id, cfg.headless, cfg.multi_gpu, cfg.capture_video,
                                 cfg.force_render, cfg, **kwargs)

    env_configurations.register("rlgpu", {"vecenv_type": "RLGPU", "env_creator": create_env})
    vecenv.register("RLGPU", lambda config_name, num_actors, **kwargs: RLGPUEnv(config_name, num_actors, **kwargs))

    params = preprocess_train_config(cfg, omegaconf_to_dict(cfg.train))
    params["params"]["config"]["log_dir"] = "ppo"  # checkpoints and tensorboard go to ./runs/ppo
    params["params"]["seed"] = cfg.seed

    recorder = Recorder()
    runner = Runner(recorder)
    runner.load(params)
    runner.reset()
    runner.run({"train": True, "play": False, "checkpoint": cfg.checkpoint, "sigma": None})
    return recorder.curves


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task_file")
    parser.add_argument("result_file")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--num-envs", type=int, default=0, help="0 keeps upstream's 2048")
    args = parser.parse_args()

    task_file = os.path.abspath(args.task_file)
    result_file = os.path.abspath(args.result_file)
    load_task(task_file)
    curves = train(args.seed, args.iterations, args.num_envs)

    metric = curves.pop(METRIC, [])
    if not metric:
        raise RuntimeError("the environment logged no %s" % METRIC)
    result = {
        "score": max(metric),
        "curves": {METRIC: metric, "reward": curves.pop(REWARD, []), REFERENCE: curves.pop(REFERENCE, [])},
        "terms": curves,  # what is left: one curve per key of the dict the candidate returns
        "metrics": {"iterations": len(metric)},
    }
    with open(result_file, "w") as fh:
        json.dump(result, fh)


if __name__ == "__main__":
    main()
