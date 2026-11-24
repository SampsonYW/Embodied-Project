"""Reusable SO-101 simulation components."""

import os

# SAPIEN reads this before its Windows renderer DLL initializes. The default
# raster cameras do not need the RT path, which requires shaderDeviceClock.
if os.name == "nt":
    os.environ.setdefault("SAPIEN_DISABLE_RAY_TRACING", "1")

from embodied_project.sim.envs import register_envs

__all__ = ["register_envs"]

