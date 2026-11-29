"""RGB-to-joint deployment assembly for simulation evaluation and the course device."""
from collections import deque

import numpy as np
import torch

from embodied_project.data.adapters import JointCalibration
from embodied_project.policy.course import CoursePolicy, DevicePredictor
from ..control.contract import history_window, rgb_views
from ..control.recurrent import Frame, batch_windows


class ObjectPolicy:
    def __init__(self, actor, detector):
        self.actor = actor
        self.detector = detector
        self.contract = actor.contract
        self.device = next(actor.parameters()).device
        self.required_cameras = self.contract.layout.cameras
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=self.contract.history)
        self.previous = np.zeros(self.contract.actions, np.float32)

    @torch.inference_mode()
    def __call__(self, observation):
        if observation["task_id"] != self.contract.task:
            raise ValueError("Policy task and observation differ")
        objects = self.detector.measure(rgb_views(self.required_cameras, observation["images"]))
        measured = observation["joint_position"]
        proprio = self.contract.proprio(self.contract.active(measured), self.previous)
        self.frames.append(Frame(torch.from_numpy(objects), torch.from_numpy(proprio)))
        window = history_window(self.frames, self.contract.history)
        chosen = self.actor(*batch_windows([window], self.device))[0].cpu().numpy()
        target = self.contract.absolute(measured, chosen)
        self.previous = chosen
        return target


def course_policy(task, *, actor, vision, calibration, device="auto"):
    from embodied_project.policy import PolicyContext
    from .plugin import policy
    ctx = PolicyContext(task)
    options = policy.configure(task, {"artifact": str(actor), "vision": str(vision), "device": device})
    feedback = policy.build(ctx, options)
    layout = feedback.contract.layout
    return CoursePolicy(layout, DevicePredictor(layout, feedback, JointCalibration.from_file(calibration, layout)))
