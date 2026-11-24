"""Gymnasium task registration."""

from __future__ import annotations

import gymnasium as gym


def register_envs() -> None:
    if "SO101Lift-v0" not in gym.registry:
        gym.register(
            id="SO101Lift-v0",
            entry_point="embodied_project.sim.envs.lift:LiftEnv",
            max_episode_steps=None,
        )


register_envs()

__all__ = ["register_envs"]

