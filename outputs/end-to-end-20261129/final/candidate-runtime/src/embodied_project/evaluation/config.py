"""Validate a batch before starting native rendering or writing results."""
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np
import yaml

from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.policy.artifacts import digest
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT
from .sampling import NATIVE_CAMERA_PROFILES, check_ranges, materialize


def _keys(value, allowed):
    if not isinstance(value, dict) or value.keys() - allowed:
        raise ValueError(f"Expected a mapping with keys from {sorted(allowed)}, got {value!r}")


def _number(value, size=None):
    a = np.asarray(value)
    if a.shape != (() if size is None else (size,)) or a.dtype.kind not in "ifu" or not np.isfinite(a).all():
        raise ValueError(f"Invalid finite number or vector: {value!r}")
    return a


def _cases(cases, task, default_noise_std_rad):
    cameras = TASKS[task].cameras
    names = set()
    if not cases:
        raise ValueError("Each job needs at least one test condition")
    for case in cases:
        _keys(case, {"name", "label", "description", "randomization", "mounts", "images", "scene", "robot","camera_profile"})
        for key, limit in (("label", 100), ("description", 1000)):
            if key in case and (not isinstance(case[key], str) or not case[key].strip() or len(case[key]) > limit):
                raise ValueError(f"Invalid condition {key}")
        if "randomization" in case:
            check_ranges(case["randomization"])
        name = case.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", name) or name in names:
            raise ValueError(f"Invalid or duplicate case name: {name!r}")
        names.add(name)
        robot = case.setdefault("robot", {})
        _keys(robot, {"initial_qpos_rad", "action_bias_rad", "action_noise_std_rad"})
        profile = case.get("camera_profile")
        if "camera_profile" in case:
            if not isinstance(profile,str) or profile not in NATIVE_CAMERA_PROFILES or task not in ("lift","stack","sort"):
                raise ValueError("Unrecognized native course camera profile or task")
            if any(case.get(k) for k in ("randomization","mounts","images","scene")) or robot.keys()-{"action_noise_std_rad"}:
                raise ValueError("The native camera profile owns camera draws and requires default course physics")
            if robot.get("action_noise_std_rad",0.) != 0 or (name=="baseline" and NATIVE_CAMERA_PROFILES[profile]!="normal"):
                raise ValueError("Native camera profiles use zero actuation noise and a nominal baseline")
        robot.setdefault("action_noise_std_rad", 0. if profile else default_noise_std_rad)
        if _number(robot.get("action_noise_std_rad", 0)) < 0:
            raise ValueError("action_noise_std_rad must be nonnegative")
        biases = robot.get("action_bias_rad", {})
        _keys(biases, set(TASKS[task].arms))
        for bias in biases.values():
            _number(bias, 6)
        if "initial_qpos_rad" in robot:
            _number(robot["initial_qpos_rad"], 6)
        scene = case.get("scene", {})
        _keys(scene, {"cube_initial_yaw_deg"} if task == "lift" else {"cube_initial_yaw_deg", "green_initial_yaw_deg"})
        for yaw in scene.values():
            _number(yaw)
        for group, fields in (("mounts", {"translation_mm", "rotation_deg"}),
                              ("images", {"exposure_ev", "rgb_gain", "blur_sigma", "radial_k1"})):
            params = case.get(group, {})
            _keys(params, set(cameras))
            for effects in params.values():
                _keys(effects, fields)
                for key, value in effects.items():
                    v = _number(value, 3 if key in ("translation_mm", "rotation_deg", "rgb_gain") else None)
                    if key == "blur_sigma" and v < 0 or key == "rgb_gain" and np.any(v <= 0):
                        raise ValueError(f"Invalid {key}: {value}")
        if name == "baseline" and (robot.keys() - {"action_noise_std_rad"} or scene or case.get("images") or case.get("mounts") or case.get("randomization")):
            raise ValueError("baseline must use nominal scene and cameras")


def read_suite(path, *, root=PROJECT_ROOT):
    return parse_suite(Path(path).read_text(encoding="utf-8"), root=root)


def parse_suite(text, *, root=PROJECT_ROOT):
    return configure_suite(yaml.safe_load(text), root=root)


def policy_asset_root(job, root, *, verify_assets=True):
    """Resolve a registered release actor's repository-relative visual, prefix and planner assets."""
    if "frozen_release" not in job:
        return root
    ref = job["frozen_release"]
    _keys(ref, {"manifest","sha256"})
    root = Path(root).resolve()
    if not isinstance(ref.get("manifest"),str) or not isinstance(ref.get("sha256"),str):
        raise ValueError("Frozen policy release requires a manifest path and SHA-256")
    manifest = (root/ref["manifest"]).resolve()
    if not manifest.is_relative_to(root/"outputs") or manifest.parts[-2:] != ("release","deployment.json") or digest(manifest)!=ref["sha256"]:
        raise ValueError("Frozen policy release manifest location or SHA-256 differs")
    data = json.loads(manifest.read_bytes())
    if data.get("format") != "three_task_course_release_v1" or job["task"] not in data.get("selected",{}):
        raise ValueError("Unknown release or unregistered task")
    item, options = data["selected"][job["task"]],job.get("parameters",{})
    runtime = manifest.parent/"runtime"
    if (job["controller"]!=item["controller"] or options.get("artifact")!=item["actor"] or options.get("sha256")!=item["sha256"]
            or options.get("feedback",{})!=item["controls"].get("feedback",{}) or
            options.get("retry_monitor_sha256")!=item["controls"].get("retry_monitor_sha256") or "bundle" in options):
        raise ValueError("Frozen policy parameters differ from the published deployment")
    if verify_assets:
        for relative,checksum in {**item["assets"],item["actor"]:item["sha256"]}.items():
            path = (runtime/relative).resolve()
            if not path.is_relative_to(runtime) or digest(path)!=checksum:
                raise ValueError("Frozen policy asset identity differs from the deployment")
    return runtime


def configure_suite(config, *, root=PROJECT_ROOT, default_noise_std_rad=DEFAULT_ACTION_NOISE_STD_RAD,
                    default_recording="trajectory"):
    """Resolve a submission into a fresh, validated configuration snapshot."""
    from embodied_project.policy import policies

    cfg = deepcopy(config)
    _keys(cfg, {"jobs"})
    jobs = cfg.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Provide a nonempty jobs list")
    registry = policies(root)
    tasks = set()
    for job in jobs:
        _keys(job, {"task", "controller", "parameters", "recording", "seeds", "grid", "cases", "max_steps", "actuation_group","frozen_release"})
        if "actuation_group" in job and (not isinstance(job["actuation_group"], str) or not job["actuation_group"].strip()):
            raise ValueError("A shared actuator-noise group must be a nonempty string")
        task = job.get("task")
        if task not in TASKS or task in tasks:
            raise ValueError(f"Unknown or duplicate job task: {task}")
        tasks.add(task)
        ident = job.get("controller")
        options = job.get("parameters", {})
        if not isinstance(options, dict):
            raise ValueError("Policy parameters must be a mapping")
        policy_root = policy_asset_root(job,root)
        current = policies(policy_root) if "frozen_release" in job else registry
        if ident not in current:
            raise ValueError(f"{task}: policy {ident!r} is unavailable")
        job["parameters"] = current[ident].configure(task, options, policy_root)
        if job.setdefault("recording", default_recording) not in ("trajectory", "full"):
            raise ValueError("每个评测回合都保存位姿。recording 可选 trajectory（位姿回放）或 full（加录相机原帧）。")
        seeds, grid = job.get("seeds"), job.setdefault("grid", [1, 1])
        if not isinstance(seeds, list) or not seeds or any(type(i) != int or i < 0 for i in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be distinct nonnegative integers")
        if not isinstance(grid, list) or len(grid) != 2 or any(type(i) != int or i < 1 for i in grid):
            raise ValueError("grid must be two positive integers")
        for k in ("max_steps",):
            if k in job and (type(job[k]) != int or job[k] < 1):
                raise ValueError(f"Expected positive integer {k}")
        if not isinstance(job.get("cases"), list):
            raise ValueError("Provide a list of cases")
        _cases(job["cases"], task, default_noise_std_rad)
        if any("camera_profile" in case for case in job["cases"]) and (grid != [1,1] or "max_steps" in job):
            raise ValueError("A native course camera profile requires the full default layout and course horizon")
    return cfg


def episodes(job):
    nx, ny = job["grid"]
    for case in job["cases"]:
        for x in range(nx):
            for y in range(ny):
                for seed in job["seeds"]:
                    layout = f"x{x}-y{y}-s{seed}"
                    yield {"task": job["task"], "case": case["name"], "layout_id": layout,
                           "cell": [x, y],
                           "episode_id": f"{job['task']}--{case['name']}--{layout}", "seed": seed,
                           "region": [[x/nx, y/ny], [(x+1)/nx, (y+1)/ny]],
                           "controller": job["controller"], "perturbation": materialize(case, job["task"], seed, (x, y))}


def plan_suite(cfg, *, episode_id=None, cases=(), episode_ids=None):
    """Group the selected episodes by job, in execution order."""
    if sum(bool(v) for v in (episode_id, cases, episode_ids)) > 1:
        raise ValueError("Select either episode_id or cases")
    chosen = set(episode_ids or ([episode_id] if episode_id else []))
    if episode_ids is not None and not chosen:
        raise ValueError("Select at least one episode")
    available = {f"{job['task']}={case['name']}" for job in cfg["jobs"] for case in job["cases"]}
    selected = set(cases or ())
    if selected - available:
        raise ValueError(f"Unknown TASK=CASE selection: {sorted(selected - available)}")
    batches = []
    for job in cfg["jobs"]:
        plan = [ep for ep in episodes(job)
                if (not chosen or ep["episode_id"] in chosen)
                and (not selected or f"{ep['task']}={ep['case']}" in selected)]
        if plan:
            batches.append((job, plan))
    if chosen - {ep["episode_id"] for _, plan in batches for ep in plan}:
        raise ValueError("Unknown episode in selection")
    if not batches:
        raise ValueError(f"No matching episodes: {episode_id}")
    return batches
