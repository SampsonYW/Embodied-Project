"""Align camera frames, joint readings and issued targets at the actor's control rate."""
from contextlib import closing
from dataclasses import dataclass

import numpy as np

from .contract import CONTROL_HZ, rgb_views


def control_frames(times, action_count):
    # Recorded rollouts omit the action after the terminal observation.
    times = np.asarray(times[:action_count], dtype=np.float64)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected increasing timestamps for demonstrated commands")
    clock = times - times[0]
    tolerance = 1e-6
    ticks = np.arange(int(np.floor((clock[-1] + tolerance) * CONTROL_HZ)) + 1) / CONTROL_HZ
    indices = np.searchsorted(clock, ticks + tolerance, side="right") - 1
    if np.any(np.diff(indices) == 0):
        raise ValueError(f"Demonstration has missing observations at {CONTROL_HZ} Hz")
    return indices


@dataclass
class Episode:
    images: np.ndarray
    proprio: np.ndarray
    actions: np.ndarray

    def windows(self, ends, history):
        indices = np.maximum(0, np.asarray(ends)[:, None] + np.arange(1 - history, 1))
        return self.images[indices], self.proprio[indices], self.actions[ends]


def read_episode(dataset, episode_id, contract, calibration=None, *, max_frames=None):
    trace = dataset.read_episode(episode_id)
    if trace.metadata["task"] != contract.task or tuple(trace.metadata["joints"]) != contract.layout.joint_fields:
        raise ValueError("Demonstration and policy joint layouts differ")
    indices = control_frames(trace.times, len(trace.actions))
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError("Expected at least one control frame")
        indices = indices[:max_frames]
    states, targets = trace.states[indices], trace.actions[indices]
    unit = trace.metadata["unit"]
    if unit == "EAI .pos":
        if calibration is None:
            raise ValueError("EAI .pos 示教需要实测关节标定文件，请在训练参数中填写 calibration。")
        states = np.stack([calibration.to_radians(x) for x in states])
        targets = np.stack([calibration.to_radians(x) for x in targets])
    elif unit != "rad":
        raise ValueError(f"Unsupported demonstration joint unit: {unit}")
    if not np.isfinite(states).all() or not np.isfinite(targets).all():
        raise ValueError("Demonstration contains nonfinite measured or commanded joints")
    actions = np.stack([contract.label(q, u) for q, u in zip(states, targets, strict=True)])
    previous = np.vstack((np.zeros_like(actions[0]), actions[:-1]))
    proprio = np.stack([contract.proprio(q, u) for q, u in zip(states, previous, strict=True)])
    cameras = contract.layout.cameras
    frames = []
    selected = getattr(dataset, "synchronized_frames_at", None)
    source = selected(episode_id, cameras, indices) if selected else dataset.synchronized_frames(episode_id, cameras)
    with closing(source) as stream:
        for index, images in stream:
            wanted = indices[len(frames)]
            if index > wanted:
                break
            if index == wanted:
                frames.append(rgb_views(cameras, images))
                if len(frames) == len(indices):
                    break
    if len(frames) != len(indices):
        raise ValueError(f"Missing synchronized RGB at frame {indices[len(frames)]} in episode {episode_id}")
    return Episode(np.stack(frames), proprio, actions)
