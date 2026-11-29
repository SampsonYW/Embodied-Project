"""Align camera frames, joint readings and issued targets at the actor's control rate."""

import numpy as np

from embodied_project.policy.contract import CONTROL_HZ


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
