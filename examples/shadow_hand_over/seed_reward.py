"""The reward the search starts from: zero everywhere. It satisfies the contract and says
nothing about how to solve the task."""

import torch
from torch import Tensor
from typing import Dict, Tuple


@torch.jit.script
def compute_reward(object_pos: Tensor, goal_pos: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
    reward = torch.zeros(object_pos.shape[0], device=object_pos.device)
    return reward, {"reward": reward}
