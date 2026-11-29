"""Retarget the successful reference waypoints relative to RGB-localized objects."""
import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.controllers.demonstrations import DEMOS
from embodied_project.perception.estimators import PoseUnavailable
from .acquisition import SETTLE_TICKS, TargetAcquisition
from .geometry import BASES, kinematics, reachable_hover


# Front-camera fits in the demonstrated layout, in metres. Each is an offline RGB annotation.
ANCHORS = {"red": (0.24462, -0.21019), "green": (0.16475, -0.24440)}
PAD = np.array([0.01, 0., -0.105])


def translated(arm, reference, shift, yaw_delta):
    """Move a demonstrated grasp in world space while retaining its approach pose."""
    model = kinematics(arm)
    q0 = np.clip(reference, *model.limits)
    overshoot = np.array(reference) - q0
    pose = model.gripper(q0)
    goal = pose[:3, 3] + pose[:3, :3] @ PAD + shift
    pitch0 = sum(q0[1:4])
    ref_heading = np.arctan2(pose[1, 0], pose[0, 0])
    for tilt in (0, -5, -10, -15, -20, -25, 5, 10):
        def forward(v):
            q = q0.copy()
            q[:3] = v
            q[3] = pitch0 + np.deg2rad(tilt) - v[1] - v[2]
            rot = model.gripper(q)
            heading = np.arctan2(rot[1, 0], rot[0, 0])
            q[4] += np.arctan2(np.sin(ref_heading + yaw_delta - heading), np.cos(ref_heading + yaw_delta - heading))
            tf = model.gripper(q)
            return tf[:3, 3] + tf[:3, :3] @ PAD, q

        v = q0[:3].copy()
        for _ in range(25):
            point, q = forward(v)
            err = goal - point
            if np.linalg.norm(err) < 0.0004:
                if np.all((q >= model.limits[0]) & (q <= model.limits[1])):
                    return q + overshoot
                break
            jac = np.column_stack([(forward(v + dv)[0] - point) / 0.001 for dv in np.eye(3)*0.001])
            step = np.linalg.lstsq(jac, err, rcond=1e-3)[0]
            v += step / max(1., np.abs(step).max() / 0.20)
    raise ValueError("Object-relative waypoint outside joint limits")


class StackPolicy:
    def __init__(self, residual, estimator):
        self.residual = residual
        self.estimator = estimator
        self.demo = DEMOS["stack"]
        self.adapt_hover = False
        self.guarded_stages = False
        self.retry_reserve = sum(p[-1] for p in self.demo.phases) + 8
        self.reset()

    def reset(self):
        self.index = self.tick = 0
        self.command = None
        self.home = self.close_jaw = self.grasp_target_xy = None
        self.acquisition = TargetAcquisition()
        self.grasp_retries = self.settle_ticks = 0
        self.rejected = False
        self.diagnostics = {}

    @property
    def needs_image(self):
        return not self.rejected and self.index == 0 and self.tick == 0

    @property
    def motion_phase(self):
        if self.rejected or self.index == len(self.demo.phases):
            return None
        return "right", self.index, self.tick, self.demo.phases[self.index][-1]

    def retry_grasp(self, arm):
        self.index = self.tick = 0
        self.close_jaw = self.grasp_target_xy = None
        self.acquisition.finish("new_attempt")

    def handle_grasp_miss(self, arm, remaining_steps, *, uncertain=False):
        if not uncertain and self.grasp_retries == 0 and remaining_steps >= self.retry_reserve:
            self.grasp_retries += 1
            self.retry_grasp(arm)
            return "retry"
        self.rejected = True
        self.diagnostics["control_failure"] = "carry_unconfirmed" if uncertain else "grasp_missed"
        return "end_episode"

    @property
    def required_cameras(self):
        return self.estimator.cameras if self.needs_image and not self.acquisition.clearing_for_ik else ()

    def __call__(self, obs):
        if self.command is None:
            self.command = np.array(obs["joint_position"], copy=True)
            self.home = self.command.copy()
        if self.rejected or self.index == len(self.demo.phases):
            if self.guarded_stages and not self.rejected:
                self.settle_ticks += 1
                if self.settle_ticks >= SETTLE_TICKS:
                    self.diagnostics["control_failure"] = "motion_complete_without_success"
            return self._action()
        row, _, reference, duration = self.demo.phases[self.index]
        if self.tick == 0:
            acquiring = self.needs_image
            solving_approach = False
            try:
                if acquiring:
                    def estimate():
                        return self.estimator.estimate(obs, ("red", "green"), self.diagnostics)
                    if self.guarded_stages and self.acquisition.clearing_for_ik:
                        raise PoseUnavailable("Retracting before a fresh IK solve")
                    poses = self.acquisition.observe(estimate, ("red", "green")) if self.guarded_stages else estimate()
                    red, self.yaw = poses["red"].xy_m, poses["red"].yaw_rad
                    self.grasp_target_xy = np.asarray(red).copy()
                    self.yaw -= np.deg2rad(-1.)  # Red heading in the annotated reference exposure.
                    green = poses["green"].xy_m
                    self.pick = np.r_[red - ANCHORS["red"], 0.] + self.residual.offset(red, BASES["right"], placing=False)
                    self.place = np.r_[green - ANCHORS["green"], 0.] + self.residual.offset(green, BASES["right"], placing=True)
                    solving_approach = True
                self.start = self.command[row].copy()
                picking = self.index < 4
                def solve(offset):
                    return translated("right", reference, offset, self.yaw if picking else 0.)
                offset = self.pick if picking else self.place
                if self.adapt_hover and self.index in (0, 3):
                    self.target = reachable_hover(solve, offset, self.diagnostics, "right", self.index)
                else:
                    self.target = solve(offset)
                if self.guarded_stages:
                    if acquiring:
                        self.acquisition.finish("recovered")
                    if self.index == 3 and self.close_jaw is not None:
                        self.start[5] = self.close_jaw
            except ValueError as exc:
                unavailable = isinstance(exc, PoseUnavailable)
                if self.guarded_stages and acquiring and (unavailable or solving_approach):
                    if not self.acquisition.recover(self.command, obs["joint_position"], row, self.home,
                                                    self.diagnostics, "right", exc, unreachable=not unavailable):
                        return self._action()
                    self.acquisition.finish("end_episode")
                self.diagnostics["rejection"] = str(exc)
                self.rejected = True
                if self.guarded_stages:
                    self.diagnostics["control_failure"] = ("target_unavailable" if unavailable else
                        "target_unreachable" if solving_approach else "invalid_observation" if acquiring else "waypoint_unreachable")
                return self._action()
        self.tick += 1
        self.command[row] = self.start + (self.target - self.start) * min(1., self.tick / (duration * self.demo.ramp))
        if self.tick == duration:
            self.tick = 0
            self.index += 1
        return self._action()

    def _action(self):
        row = ARM_INDEX["right"]
        action = self.command.copy()
        action[row] = np.clip(action[row], *kinematics("right").limits)
        return action
