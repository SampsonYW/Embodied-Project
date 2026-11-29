"""Fixed-seed trajectories in absolute simulation joint radians."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointTrajectory:
    seed: int
    ramp: float
    phases: tuple

    def actions(self, initial):
        action = initial.copy()
        for row, phase, pose, duration in self.phases:
            start = action[row].copy()
            delta = np.asarray(pose) - start
            for step in range(1, duration + 1):
                action[row] = start + delta * min(1.0, step / (duration * self.ramp))
                yield phase, action


class TrajectoryPolicy:
    def __init__(self, trajectory):
        self.trajectory = trajectory
        self.reset()

    def reset(self):
        self.actions = None
        self.target = None

    def __call__(self, observation):
        if self.actions is None:
            self.actions = self.trajectory.actions(observation["joint_position"])
        item = next(self.actions, None)
        if item is not None:
            _, self.target = item
        return self.target.copy()
