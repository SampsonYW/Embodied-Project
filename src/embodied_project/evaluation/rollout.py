"""Seeded evaluation shared by expert and learned policies."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

Policy = Callable[[dict[str, Any]], np.ndarray]


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    success: bool
    num_steps: int
    termination_reason: str


def evaluate_policy(
    env: gym.Env,
    policy: Policy,
    seeds: Iterable[int],
) -> list[EpisodeResult]:
    """Evaluate one policy without excluding failures or timeouts."""

    results: list[EpisodeResult] = []
    for seed in seeds:
        observation, _ = env.reset(seed=seed)
        terminated = False
        truncated = False
        steps = 0
        info: dict[str, Any] = {}
        while not (terminated or truncated):
            action = policy(observation)
            observation, _, terminated, truncated, info = env.step(action)
            steps += 1
        success = bool(info.get("task_metrics", {}).get("success", terminated))
        reason = "success" if success else "time_limit" if truncated else "unknown"
        results.append(
            EpisodeResult(
                seed=int(seed),
                success=success,
                num_steps=steps,
                termination_reason=reason,
            )
        )
    return results

