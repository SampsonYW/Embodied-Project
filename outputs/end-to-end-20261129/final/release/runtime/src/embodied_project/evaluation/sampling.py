"""Materialize each joint test condition from an independent reproducible random stream."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np


RANGE_NAMES = {"cube_yaw_deg", "front_translation_mm", "front_rotation_deg", "radial_k1", "exposure_ev"}
NATIVE_CAMERA_PROFILES = {"native_course_rgb_nominal_v1":"normal", "native_course_rgb_full_v1":"strong"}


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
    if "camera_profile" in case:
        from embodied_project.strategies.control.observation_conditions import scene_record
        realized = scene_record(task, seed, NATIVE_CAMERA_PROFILES[case["camera_profile"]])
        realized["name"] = case["name"]
        return realized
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


def world_signature(env, state, seed):
    """Capture the actual native scene immediately after reset and before any action."""
    import sapien
    sim = env.unwrapped
    cubes, robots = {}, {}
    for color in ("red", "green"):
        cube = getattr(sim, color + "_cube", None)
        if cube is None:
            continue
        body = cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        mats = [[shape.physical_material.static_friction, shape.physical_material.dynamic_friction,
                 shape.physical_material.restitution] for shape in body.collision_shapes]
        cubes[color] = dict(pose=cube.get_pose().to_transformation_matrix(), mass=body.mass, inertia=body.inertia,
                            velocity=body.linear_velocity, angular_velocity=body.angular_velocity, materials=mats)
    for arm, robot in sim.robots.items():
        art = robot.articulation
        robots[arm] = dict(base=art.get_root_pose().to_transformation_matrix(), qpos=art.get_qpos(), qvel=art.get_qvel())
    data = dict(seed=seed, task_settings=asdict(sim.task_config), cubes=cubes, robots=robots,
                         initial_joints=state["joint_position"], actuator_noise_std_rad=0.)
    data = json.loads(json.dumps(data,allow_nan=False,default=lambda a:np.asarray(a).tolist()))
    signature = sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return dict(sha256=signature,state=data)
