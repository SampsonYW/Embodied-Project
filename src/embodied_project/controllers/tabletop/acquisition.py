"""Bound a lost-target acquisition by physical ticks, including intermittent visibility."""

import numpy as np

from embodied_project.perception.estimators import PoseUnavailable
from embodied_project.rig import CENTER_CELL, CUBE_HALF_SIZE_M
from embodied_project.controllers.gripper_geometry import pad_midpoint_in_gripper
from embodied_project.controllers.tabletop.geometry import kinematics


def clear_of_shared_area(arm, q):
    tf = kinematics(arm).gripper(q)
    pad = tf[:3, 3] + tf[:3, :3] @ pad_midpoint_in_gripper(q[5])
    side = 1 if arm == "left" else -1
    return min(tf[2, 3], pad[2]) > 4*CUBE_HALF_SIZE_M and min(side*tf[1, 3], side*pad[1]) > CENTER_CELL[3]


def camera_clear_pose(arm, current, home):
    target = home.copy()
    target[5] = current[5]
    if np.max(np.abs(current[:5] - home[:5])) <= .05:
        # At park the vertical shoulder axis changes the arm's silhouette without lowering the wrist.
        pan = np.deg2rad(7.) * (1 if arm == "right" else -1)
        candidate = target.copy()
        candidate[0] = np.clip(target[0] + pan, *kinematics(arm).limits[:, 0])
        if all(clear_of_shared_area(arm, q) for q in (current, .5*(current+candidate), candidate)):
            return candidate
    return target


class TargetAcquisition:
    WAIT, RETRACT, LIMIT = 3, 12, 18

    def __init__(self):
        self.reset()

    def reset(self):
        self.ticks = 0
        self.previous = self.start = self.target = self.event = None
        self.ik_retries = 0

    def observe(self, estimate, colors):
        try:
            poses = estimate()
        except PoseUnavailable:
            self.previous = None
            raise
        if self.ticks:
            xy = np.stack([poses[color].xy_m for color in colors])
            previous, self.previous = self.previous, xy.copy()
            if previous is None or np.any(np.linalg.norm(xy - previous, axis=1) > CUBE_HALF_SIZE_M):
                raise PoseUnavailable("Waiting for two consistent front observations")
        return poses

    def recover(self, command, measured, row, home, diagnostics, arm, reason, *, unreachable=False):
        """Clear the view from a parked posture or retract to park. Preserve the jaw setpoint."""
        if self.event is None:
            self.start = command[row].copy()
            self.target = camera_clear_pose(arm, measured[row], home[row])
            motion = "outward_pan" if self.target[0] != home[row, 0] else "return_to_park"
            self.event = dict(arm=arm, first_reason=str(reason), outcome="reobserving", motion=motion)
            diagnostics.setdefault("target_acquisition", []).append(self.event)
        if unreachable:
            self.ik_retries += 1
            self.previous = None
        self.ticks += 1
        fraction = np.clip((self.ticks - self.WAIT) / self.RETRACT, 0., 1.)
        command[row, :5] = self.start[:5] + fraction * (self.target[:5] - self.start[:5])
        self.event.update(ticks=self.ticks, last_reason=str(reason))
        return self.ticks >= self.LIMIT or self.ik_retries >= 2

    @property
    def clearing_for_ik(self):
        return self.ik_retries > 0 and self.ticks < self.WAIT + self.RETRACT

    def finish(self, outcome):
        if self.event is not None:
            self.event["outcome"] = outcome
        self.reset()


# Allow the physical settling and course success streak after the last planned movement.
SETTLE_TICKS = 24
