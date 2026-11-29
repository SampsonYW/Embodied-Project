"""Lift a tabletop cube using a metric pose estimate and measured joint angles."""
import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.perception.camera_model import wrist_mount_matrix
from embodied_project.rig import CUBE_HALF_SIZE_M, RIGHT_BASE_XYZ, SO101_URDF
from .kinematics import ArmKinematics


class LiftPoseController:
    def __init__(self, config, estimate_pose):
        self.config = config
        self.estimate_pose = estimate_pose
        self.half = CUBE_HALF_SIZE_M
        base = np.eye(4)
        base[:3, 3] = RIGHT_BASE_XYZ
        self.arm = ArmKinematics(SO101_URDF, base)
        mount = self.arm.origins[-1]
        self.wrist_mount = mount @ wrist_mount_matrix("eai", "right", mount)
        self.reset()

    def reset(self):
        self.phase = 0
        self.step = 0
        self.target = None
        self.diagnostics = {}

    def _locate(self, obs, q, wrist):
        view = "right_wrist" if wrist else "front"
        wrist_pose = self.arm.gripper(q) @ self.wrist_mount if wrist else None
        try:
            estimate = self.estimate_pose(obs, view, wrist_pose, self.half)
            if estimate.outline_iou is not None:
                self.diagnostics[f"{view}_iou"] = float(estimate.outline_iou)
                if estimate.outline_iou < self.config.min_outline_iou:
                    raise ValueError("Incomplete cube outline")
            xy = np.asarray(estimate.xy_m, dtype=float)
            if wrist and np.linalg.norm(xy - self.xy) > self.config.max_wrist_correction_m:
                raise ValueError("Pose correction exceeds the configured distance")
        except ValueError as exc:
            self.diagnostics[f"{view}_rejection"] = str(exc)
            return False
        self.xy = xy
        self.heading = np.deg2rad(estimate.heading_deg)
        self.diagnostics["pose_source"] = estimate.source
        self.diagnostics[f"{estimate.source}_xy_m"] = xy.tolist()
        self.diagnostics[f"{estimate.source}_heading_deg"] = float(estimate.heading_deg)
        return True

    def __call__(self, observation):
        action = observation["joint_position"].copy()
        row = ARM_INDEX["right"]
        q = action[row]
        if self.phase >= 4:
            if self.target is not None:
                action[row] = self.target
            return action
        config = self.config
        if self.step == 0:
            if self.phase == 0 and not self._locate(observation, q, False):
                self.phase = 4
                return action
            if self.phase == 1:
                self._locate(observation, q, True)
            self.start = q.copy()
            if self.phase == 2:
                self.target = self.target.copy()
                self.target[-1] = config.closed_rad
            else:
                dz = (config.hover_m, 0, 0, config.lift_m)[self.phase]
                opening = config.closed_rad if self.phase == 3 else config.open_rad
                try:
                    self.target = self.arm.grasp(np.r_[self.xy, self.half + dz], self.heading,
                                                 opening, q, config.tool_point_m)
                except ValueError as exc:
                    self.diagnostics["unreachable"] = str(exc)
                    self.phase = 4
                    return action
        duration = config.phase_steps[self.phase]
        self.step += 1
        action[row] = self.start + (self.target - self.start) * min(1, self.step / (0.75 * duration))
        if self.step == duration:
            self.step = 0
            self.phase += 1
        return action
