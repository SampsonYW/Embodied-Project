"""Materialize each joint test condition from an independent reproducible random stream."""
from copy import deepcopy
from hashlib import sha256

import numpy as np


RANGE_NAMES = {"cube_yaw_deg", "front_translation_mm", "front_rotation_deg", "radial_k1", "exposure_ev"}


def check_ranges(ranges):
    if not isinstance(ranges, dict) or not ranges or ranges.keys() - RANGE_NAMES:
        raise ValueError("Unknown or empty randomization ranges")
    for name, bounds in ranges.items():
        values = np.asarray(bounds)
        if (values.shape != (2,) or values.dtype.kind not in "ifu"
                or not np.isfinite(values).all() or values[0] > values[1]):
            raise ValueError(f"{name} requires finite [minimum, maximum]")


def scenario_seed(task, seed, cell, stream):
    # Python hash() is process-randomized; a stable digest makes each replay portable.
    key = int.from_bytes(sha256(task.encode()).digest()[:4], "little")
    return int(np.random.SeedSequence([seed, key, *cell, stream]).generate_state(1)[0])


def materialize(case, task, seed, cell):
    realized = deepcopy(case)
    ranges = realized.pop("randomization", None)
    if not ranges:
        return realized
    rng = np.random.default_rng(scenario_seed(task, seed, cell, 1))

    def draw(name, count=None):
        values = rng.uniform(*ranges[name], size=count)
        return float(values) if count is None else values.tolist()

    if "cube_yaw_deg" in ranges:
        scene = realized.setdefault("scene", {})
        scene["cube_initial_yaw_deg"] = draw("cube_yaw_deg")
        if task != "lift":
            scene["green_initial_yaw_deg"] = draw("cube_yaw_deg")
    for name, field in (("front_translation_mm", "translation_mm"), ("front_rotation_deg", "rotation_deg")):
        if name in ranges:
            realized.setdefault("mounts", {}).setdefault("front", {})[field] = draw(name, 3)
    for name in ("radial_k1", "exposure_ev"):
        if name in ranges:
            realized.setdefault("images", {}).setdefault("front", {})[name] = draw(name)
    return realized
