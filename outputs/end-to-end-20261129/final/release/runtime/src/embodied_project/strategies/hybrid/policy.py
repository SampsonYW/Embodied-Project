"""Closed-loop contact corrections. The planner owns all long-range motions."""
from collections import deque

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.conventions import ARM_INDEX
from embodied_project.strategies.control.contract import IMAGE_HW, history_window, rgb_views
from embodied_project.strategies.control.recurrent import Frame, batch_windows
from embodied_project.strategies.structured.geometry import OBJECTS


LIMITS_RAD = np.array([.035, .045, .045, .05, .07, .22], dtype=np.float32)
WEIGHT_SHAPE = (2, 7, 6)  # pick/place, six joint offsets plus retry, six input features


class LearnedMasks:
    def __init__(self, detector):
        self.detector = detector

    @torch.inference_mode()
    def __call__(self, image):
        small = cv2.resize(image, IMAGE_HW[::-1], interpolation=cv2.INTER_AREA)
        rgb = torch.from_numpy(np.ascontiguousarray(small.transpose(2, 0, 1))).unsqueeze(0)
        logits = self.detector(rgb.to(self.detector.mean.device))
        logits = F.interpolate(logits, size=image.shape[:2], mode="bilinear", align_corners=False)
        score, ids = logits.softmax(1).max(1)
        ids = ids.masked_fill(score < .5, 0)[0].cpu().numpy()
        return {name: (ids == i+1).astype(np.uint8) for i, name in enumerate(OBJECTS)}


class HybridPolicy:
    def __init__(self, planner, detector, prior, weights, stride=4):
        self.planner, self.detector, self.prior = planner, detector, prior
        self.contract = prior.contract
        self.device = next(prior.parameters()).device
        self.weights = np.asarray(weights, dtype=np.float32)
        if self.weights.shape != WEIGHT_SHAPE or not np.isfinite(self.weights).all() or stride < 1:
            raise ValueError("Invalid hybrid contact policy")
        self.active = bool(np.any(self.weights))
        self.stride = stride
        self.reset()

    def reset(self):
        self.planner.reset()
        self.history = deque(maxlen=self.contract.history)
        self.previous = np.zeros(self.contract.actions, np.float32)
        self.objects = None
        self.offset = np.zeros(6, np.float32)
        self.retry_score = 0.
        self.retried = set()
        self.diagnostics = self.planner.diagnostics
        self.diagnostics.update(local_updates=0, grasp_retries=0)

    def _phase(self):
        phase = self.planner.motion_phase
        if self.active and phase and phase[1] in (1, 2, 3, 5, 6):
            return phase
        return None

    def _observe_now(self, phase):
        _, index, tick, duration = phase
        return self.objects is None or tick % self.stride == 0 or (index == 3 and tick == duration-1)

    @property
    def required_cameras(self):
        phase = self._phase()
        if phase and self._observe_now(phase):
            return self.contract.layout.cameras
        return self.planner.required_cameras

    @torch.inference_mode()
    def _update(self, phase, obs, fresh):
        arm, index, tick, duration = phase
        cameras = self.contract.layout.cameras
        if fresh:
            self.objects = self.detector.measure(rgb_views(cameras, obs["images"]))
        q = self.contract.active(obs["joint_position"])
        self.history.append(Frame(torch.from_numpy(self.objects),
                                  torch.from_numpy(self.contract.proprio(q, self.previous))))
        if not fresh:
            return
        window = history_window(self.history, self.contract.history)
        prior = self.prior(*batch_windows([window], self.device))[0].cpu().numpy().reshape(-1, 6)
        view = self.objects[cameras.index(arm + "_wrist")]
        target = view[int(arm == "left")]
        xy = target[:2].copy()
        if self.contract.task == "stack" and index >= 5 and min(view[:, -1]) > 0:
            xy = view[0, :2] - view[1, :2]
        features = np.ones((7, 6), np.float32)
        features[:, 1:5] = [*xy, target[-1], 2*tick/max(1, duration-1)-1]
        arm_index = self.contract.layout.arms.index(arm)
        features[:6, 5] = prior[arm_index]
        features[6, 5] = q.reshape(-1, 6)[arm_index, -1]
        signals = np.tanh((self.weights[int(index >= 5)] * features).sum(axis=1))
        self.offset = signals[:6] * LIMITS_RAD
        self.retry_score = float(signals[6])
        self.diagnostics["local_updates"] += 1

    def __call__(self, obs):
        phase = self._phase()
        nominal = self.planner(obs)
        if not self.active:
            return nominal
        cmd = nominal
        if phase:
            arm, index, tick, duration = phase
            self._update(phase, obs, self._observe_now(phase))
            row = ARM_INDEX[arm]
            cmd = nominal.copy()
            cmd[row] = np.clip(nominal[row] + self.offset, self.contract.lower, self.contract.upper)
            if index == 3 and tick == duration-1 and arm not in self.retried and self.retry_score > .7:
                self.planner.retry_grasp(arm)
                self.retried.add(arm)
                self.diagnostics["grasp_retries"] += 1
        else:
            self.objects = None
            self.history.clear()
        self.previous = self.contract.label(self.contract.active(obs["joint_position"]), self.contract.active(cmd))
        return cmd
