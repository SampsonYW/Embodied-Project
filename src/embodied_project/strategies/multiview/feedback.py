"""Causal actor inputs. The feedback loop has no access to an environment or reward."""
from collections import deque
from typing import NamedTuple

import numpy as np
import torch

from .contract import history_window, rgb_views
from .model import load_actor, select_device


class Frame(NamedTuple):
    features: torch.Tensor
    proprio: torch.Tensor


def batch_windows(windows, device):
    features = torch.stack([torch.stack([f.features for f in w]) for w in windows])
    proprio = torch.stack([torch.stack([f.proprio for f in w]) for w in windows])
    return features.to(device), proprio.to(device)


class Feedback:
    def __init__(self, actor):
        self.actor = actor
        self.contract = actor.contract
        self.device = next(actor.parameters()).device
        self.required_cameras = self.contract.layout.cameras
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=self.contract.history)
        self.previous = np.zeros(self.contract.actions, dtype=np.float32)

    @torch.no_grad()
    def observe(self, observation):
        if observation["task_id"] != self.contract.task:
            raise ValueError("Policy task and observation differ")
        images = rgb_views(self.required_cameras, observation["images"])
        angles = self.contract.active(observation["joint_position"])
        proprio = self.contract.proprio(angles, self.previous)
        features = self.actor.encode(torch.from_numpy(images).to(self.device))
        self.frames.append(Frame(features.to(dtype=torch.float16, device="cpu"), torch.from_numpy(proprio)))
        return history_window(self.frames, self.contract.history)

    @torch.no_grad()
    def choose(self, window, *, explore=False):
        args = batch_windows([window], self.device)
        if explore:
            action, _ = self.actor.sample(*args)
        else:
            mean, _ = self.actor.distribution(*args)
            action = mean.tanh()
        return action[0].cpu().numpy()

    def command(self, measured, chosen):
        target = self.contract.absolute(measured, chosen)
        self.previous = np.array(chosen, dtype=np.float32, copy=True)
        return target

    def __call__(self, observation):
        chosen = self.choose(self.observe(observation))
        return self.command(observation["joint_position"], chosen)


def course_policy(task, *, weights, calibration, device="auto"):
    from embodied_project.data.adapters import JointCalibration
    from embodied_project.policy.course import CoursePolicy, DevicePredictor
    policy = Feedback(load_actor(weights, task, select_device(device)))
    layout = policy.contract.layout
    return CoursePolicy(layout, DevicePredictor(layout, policy, JointCalibration.from_file(calibration, layout)))
