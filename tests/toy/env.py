"""A point robot on a grid, with the target at (8, 0).

The reward is called once per step as compute_reward(x, y, next_x, next_y, at_goal, blocked, step).
"""


def success_rate(episodes):
    return sum(episode["at_goal"] for episode in episodes) / max(1, len(episodes))
