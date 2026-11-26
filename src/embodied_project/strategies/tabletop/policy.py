"""Task-space pick and place using RGB localization and measured joint feedback."""
from dataclasses import dataclass

import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.perception.estimators import PoseEstimator
from embodied_project.rig import CUBE_HALF_SIZE_M, LEFT_CELL, LIFT_CELL
from .geometry import BASES, cell_center, kinematics
from .prior import StackPolicy


# Effective pad contact points in gripper_link coordinates for open and loaded grasps.
TOOLS = {"lift": ((0.044, 0., -0.103), (0.011, 0., -0.108)),
         "sort": ((0.025, 0., -0.100), (0.017, 0., -0.100))}


def make_policy(task, residual, estimator: PoseEstimator):
    if task == "stack":
        return StackPolicy(residual, estimator)
    return PickPlacePolicy(task, residual, estimator)


@dataclass(frozen=True)
class Motion:
    xyz: np.ndarray | None
    opening: float
    steps: int
    home: bool = False


class PickPlacePolicy:
    """Each leg requests a new object pose before moving an arm toward it."""
    def __init__(self, task, residual, estimator):
        if task not in TOOLS:
            raise ValueError(f"Unsupported tabletop task {task}")
        self.task = task
        self.residual = residual
        self.estimator = estimator
        self.reset()

    def reset(self):
        self.leg = self.phase = self.tick = 0
        self.motions = []
        self.finished = False
        self.command = None
        self.diagnostics = {}

    @property
    def needs_image(self):
        return not self.finished and not self.motions

    @property
    def required_cameras(self):
        return self.estimator.cameras if self.needs_image else ()

    def _plan(self, observation):
        self.arm = "left" if self.leg else "right"
        color = "green" if self.leg else "red"
        pose = self.estimator.estimate(observation, (color,), self.diagnostics)[color]
        source, self.heading = pose.xy_m, pose.yaw_rad
        base = BASES[self.arm]
        pick = np.r_[source, CUBE_HALF_SIZE_M] + self.residual.offset(source, base, placing=False)
        up = np.array([0., 0., 0.074])
        self.motions = [Motion(pick + up, 1., 24), Motion(pick, 1., 22), Motion(None, 0.09, 20),
                        Motion(pick + up, 0.09, 26)]
        if self.task == "lift":
            return
        dest = cell_center(LEFT_CELL if self.arm == "left" else LIFT_CELL)
        height = CUBE_HALF_SIZE_M + 0.004
        place = np.r_[dest, height] + self.residual.offset(dest, base, placing=True)
        self.motions.extend([Motion(place + up * 0.8, 0.09, 28), Motion(place, 0.09, 25),
                             Motion(None, 0.78, 16), Motion(place + up * 0.8, 1., 18)])
        if self.task == "sort" and self.leg == 0:
            self.motions.append(Motion(None, 1., 21, home=True))

    def __call__(self, observation):
        measured = observation["joint_position"]
        if self.command is None:
            self.command = np.array(measured, copy=True)
        if self.finished:
            return self.command.copy()
        try:
            if self.needs_image:
                self._plan(observation)
            move = self.motions[self.phase]
            row = ARM_INDEX[self.arm]
            if self.tick == 0:
                self.start = np.asarray(measured[row]).copy()
                if move.home:
                    self.target = np.array([0., 0., 0., 0., 0., move.opening])
                elif move.xyz is None:
                    self.target = self.command[row].copy()
                    self.target[-1] = move.opening
                else:
                    self.target = kinematics(self.arm).grasp(move.xyz, self.heading, move.opening, self.start,
                                                            TOOLS[self.task][int(move.opening < 0.4)])
            self.tick += 1
            fraction = min(1., self.tick / (0.76 * move.steps))
            self.command[row] = self.start + fraction * (self.target - self.start)
            if self.tick == move.steps:
                self.tick = 0
                self.phase += 1
                if self.phase == len(self.motions):
                    self.motions = []
                    self.phase = 0
                    self.leg += 1
                    self.finished = self.leg >= (2 if self.task == "sort" else 1)
        except ValueError as exc:
            self.diagnostics["rejection"] = str(exc)
            self.finished = True
        return self.command.copy()
