"""A backend that trains nothing: the score is a hash of the candidate's source and the seed."""

import hashlib

from arbo import Backend, TrainResult


class ToyBackend(Backend):
    def train(self, task, reward, *, seed=0):
        compile(reward, "reward.py", "exec")  # a candidate that does not compile fails
        score = int(hashlib.sha256(f"{reward}{seed}".encode()).hexdigest()[:6], 16) / 0xFFFFFF
        return TrainResult(score=score, terms={"distance": [-1.0, -0.5, -0.1]},
                           curves={"reward": [0.1, 0.3, score], task.metric.key: [0.0, score / 2, score]},
                           log="trained")
