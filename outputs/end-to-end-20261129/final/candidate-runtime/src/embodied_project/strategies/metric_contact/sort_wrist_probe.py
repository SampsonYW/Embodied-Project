"""Pair a frozen Sort policy with a single-arm wrist-position oracle during grasping."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path

import numpy as np
import torch

from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.hybrid.training import HANDOFF_FRAMES, HANDOFF_M
from embodied_project.strategies.neural_contact.sampler import contacting_pads
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import DEFAULT_GAMMA, policy
from .evaluate import AuditSampler, check_excluded
from .gripper_geometry import PAD_POINTS


ARMS = {"right": "red", "left": "green"}
METHODS = {"reference": None, "oracle_right": "right", "oracle_left": "left"}
FIXED, MOVING = "gripper_link", "moving_jaw_so101_v1_link"
FORMAT = "sort_paired_wrist_position_probe_v1"


def geometry(cube_pose, fixed_pose, moving_pose):
    """Use the same articulated pad landmarks, origin and rotation as the fitted wrist labels."""
    fixed = (fixed_pose @ PAD_POINTS[FIXED])[:3]
    moving = (moving_pose @ PAD_POINTS[MOVING])[:3]
    jaw = moving - fixed
    width = np.linalg.norm(jaw)
    if width < 1e-7:
        raise ValueError("Coincident pad landmarks cannot define a closing axis")
    rotation = fixed_pose[:3, :3]
    relative = (cube_pose[:3, 3] - .5 * (fixed + moving)) @ rotation
    return relative, rotation, jaw / width, float(width)


def signed_error(estimate, truth, rotation, jaw):
    """Millimetres, prediction minus truth. Jaw points from the fixed pad to the moving pad."""
    world = rotation @ (np.asarray(estimate) - truth) * 1000.
    across = np.cross([0., 0., 1.], jaw)
    length = np.linalg.norm(across)
    # Across is horizontal; the true closing axis need not itself be level.
    return dict(jaw_mm=float(world @ jaw), across_mm=float(world @ across / length) if length > 1e-7 else None,
                up_mm=float(world[2]), norm_mm=float(np.linalg.norm(world)))


class Prefix:
    """Exact streaming fingerprints of every deployment observation and command before intervention."""
    def __init__(self):
        self.parts = {name: sha256() for name in ("state", "rgb", "issued", "applied")}
        self.commands = 0
        self.noise_draws = []

    def add(self, part, name, value):
        arr = np.ascontiguousarray(value)
        h = self.parts[part]
        h.update(f"{name}|{arr.dtype.str}|{arr.shape}|".encode())
        h.update(memoryview(arr).cast("B"))

    def observation(self, obs, phase, physics, bodies):
        self.add("state", "clock", [self.commands, -1 if not phase else int(phase[0] == "right"),
                                    *([-1, -1, -1] if not phase else phase[1:])])
        self.add("state", "measured_q", obs["joint_position"])
        for i, robot in enumerate(physics.robots):
            self.add("state", f"dq{i}", robot.get_qvel())
        for i, (cube, body) in enumerate(zip(physics.cubes, bodies, strict=True)):
            self.add("state", f"cube{i}", cube.get_pose().to_transformation_matrix())
            self.add("state", f"velocity{i}", np.r_[body.linear_velocity, body.angular_velocity])
        self.add("rgb", "step", [self.commands])
        for camera, rgb in sorted(obs["images"].items()):
            self.add("rgb", camera, rgb)

    def actuator(self, original):
        # Observe the actual floating-point Gaussian draw *before* addition to the target.
        # Subtracting two float32 joint targets after the fact would include rounding.
        rng = original.rng
        draws = self.noise_draws

        class TapNormal:
            def normal(self, *args, **kwargs):
                sample = rng.normal(*args, **kwargs)
                draws.append(sha256(np.ascontiguousarray(sample)).digest())
                return sample

        if original.std_rad:
            original.rng = TapNormal()

        def traced(command):
            applied = original(command)
            self.add("issued", "q", command)
            self.add("applied", "q", applied)
            self.commands += 1
            if original.std_rad and self.commands != len(draws):
                raise ValueError("Expected one joint-noise vector for every physical command")
            return applied
        return traced

    def snapshot(self):
        return dict(steps=self.commands, **{k: h.hexdigest() for k, h in self.parts.items()})


class WristProbe:
    """An instance-local tap. The planner keeps its original sensor and the deployed cadence."""
    def __init__(self, sensor, oracle_arm, live_geometry, prefix):
        self.sensor, self.oracle_arm = sensor, oracle_arm
        self.live_geometry, self.prefix = live_geometry, prefix
        self.first, self.readings = {}, {arm: [] for arm in ARMS}
        self.latest = None

    def begin(self, step, phase):
        # The planner advances internally before MetricPolicy calls sensor.measure.
        self.step, self.phase, self.current = step, phase, None

    def measure(self, front, wrist, q, arm):
        measured = self.sensor.measure(front, wrist, q, arm)
        if not self.phase or self.phase[1] not in (1, 2):
            return measured
        if arm != self.phase[0]:
            raise ValueError("Deployment requested a different wrist from the active arm")
        if arm not in self.first:
            self.first[arm] = self.prefix.snapshot()
        color = ARMS[arm]
        xy, original, probability = measured[color]
        self.current = self.live_geometry(arm)
        used = original
        if arm == self.oracle_arm:
            used = self.current[0].astype(np.asarray(original).dtype)
            measured = dict(measured)
            measured[color] = (xy, used, probability)
        self.latest = (arm, self.phase[1], self.step, original, used, xy, probability)
        return measured

    def record(self, decision):
        if decision is None or decision.phase not in (1, 2):
            return
        arm, phase, source_step, original, used, xy, probability = self.latest
        if (arm, phase) != (decision.arm, decision.phase):
            raise ValueError("The deployed policy reused a wrist reading from a different phase")
        truth, rotation, jaw, width = self.current if self.current is not None else self.live_geometry(arm)
        self.readings[arm].append(dict(step=self.step, phase=phase, tick=int(decision.tick),
            reading_age_steps=self.step - source_step, front_xy_m=np.asarray(xy).tolist(), probability=float(probability),
            predicted_rel_m=np.asarray(original).tolist(), used_rel_m=np.asarray(used).tolist(), true_rel_m=truth.tolist(),
            jaw_width_mm=1000.*width, actual_center_along_jaw_mm=float(1000.*jaw @ rotation @ truth),
            error=signed_error(original, truth, rotation, jaw), used_error=signed_error(used, truth, rotation, jaw)))


class GraspEvents:
    def __init__(self):
        self.arms = {arm: dict(close=None, lift=None, close_steps=0, fixed_contact_steps=0, moving_contact_steps=0,
                               both_contact_steps=0, first_both_step=None) for arm in ARMS}
        self.streak = dict.fromkeys(ARMS, 0)

    def observe(self, arm, phase, tick, length, step, fixed, moving, bottom, ended):
        record = self.arms[arm]
        both = fixed and moving
        if phase == 2:
            record["close_steps"] += 1
            record["fixed_contact_steps"] += int(fixed)
            record["moving_contact_steps"] += int(moving)
            record["both_contact_steps"] += int(both)
            if both and record["first_both_step"] is None:
                record["first_both_step"] = step
        else:
            self.streak[arm] = self.streak[arm] + 1 if both and bottom >= HANDOFF_M else 0
        if tick + 1 == length or ended:
            event = dict(step=step, tick=tick, completed_phase=tick + 1 == length, fixed_pad=fixed,
                         moving_pad=moving, both_pads=both, bottom_m=bottom)
            if phase == 3:
                event.update(bilateral_clear_streak=self.streak[arm], verified_lift=self.streak[arm] >= HANDOFF_FRAMES)
            record["close" if phase == 2 else "lift"] = event


def compare_prefix(reference, candidate, arm):
    a, b = reference["first_pick"].get(arm), candidate["first_pick"].get(arm)
    different = []
    if (a is None) != (b is None):
        different.append("reach")
    if reference["condition"] != candidate["condition"]:
        different.append("reset")
    # If neither branch reached the arm, every control step should still be identical.
    x = a if a is not None else reference["complete"]
    y = b if b is not None else candidate["complete"]
    different.extend(k for k in x if x[k] != y[k])
    nr, nc = reference["_noise_draws"], candidate["_noise_draws"]
    shared = min(len(nr), len(nc))
    if nr[:shared] != nc[:shared]:
        different.append("noise_draws")
    if bool(nr) != bool(nc):
        different.append("noise_enabled")
    return dict(matched=not different, differing=different, reference_reached=a is not None,
                candidate_reached=b is not None, reference_steps=x["steps"], candidate_steps=y["steps"],
                common_noise_steps=shared, reference_common_noise_sha256=sha256(b"".join(nr[:shared])).hexdigest(),
                candidate_common_noise_sha256=sha256(b"".join(nc[:shared])).hexdigest())


class Worker:
    def __init__(self, root, checkpoint, expected_hash, device, noise):
        if digest(checkpoint) != expected_hash:
            raise ValueError("Frozen Sort actor changed during this diagnostic")
        actor, meta = policy.load_actor(checkpoint, task="sort", device="cpu")
        self.sampler = AuditSampler(root, meta, device, DEFAULT_GAMMA["sort"], noise, 0., None)
        self.sampler.actor.load_state_dict(actor.state_dict())
        self.controller = self.sampler.policy
        self.sensor = self.controller.sensor
        self.sim = self.sampler.env.unwrapped
        self.links = {arm: {link.name: link for link in self.sim.robots[arm].articulation.links
                            if link.name in PAD_POINTS} for arm in ARMS}
        if any(set(links) != set(PAD_POINTS) for links in self.links.values()):
            raise ValueError("Sort probe requires both SO-101 pad landmarks on each arm")

    def geometry(self, arm):
        links = self.links[arm]
        return geometry(getattr(self.sim, ARMS[arm] + "_cube").get_pose().to_transformation_matrix(),
                        links[FIXED].entity_pose.to_transformation_matrix(),
                        links[MOVING].entity_pose.to_transformation_matrix())

    @torch.inference_mode()
    def episode(self, seed, method):
        sampler = self.sampler
        case, physics, state, metrics = sampler.reset(seed)
        trace, events = Prefix(), GraspEvents()
        bodies = [body for body, _, _ in sampler.physics]
        physics.actuate = trace.actuator(physics.actuate)
        tap = WristProbe(self.sensor, METHODS[method], self.geometry, trace)
        self.controller.sensor = tap
        try:
            while True:
                phase = self.controller.planner.motion_phase
                obs = sampler.observation(state, case)
                trace.observation(obs, phase, physics, bodies)
                tap.begin(trace.commands, phase)
                command = self.controller(obs)
                tap.record(self.controller.last_decision)
                state, _, terminal, truncated, metrics = physics.step(command)
                ended = terminal or truncated
                if phase and phase[1] in (2, 3):
                    arm, stage, tick, length = phase
                    cube = getattr(self.sim, ARMS[arm] + "_cube")
                    pose = cube.get_pose().to_transformation_matrix()
                    bottom = float(pose[2, 3] - self.sim.task_config.cube_half_size_m * np.abs(pose[2, :3]).sum())
                    fixed, moving = (bool(contacting_pads(self.sim, cube, {self.links[arm][name].entity}))
                                     for name in (FIXED, MOVING))
                    events.observe(arm, stage, tick, length, trace.commands, fixed, moving, bottom, ended)
                if ended:
                    trace.observation(dict(state, images={}), None, physics, bodies)
                    break
        finally:
            self.controller.sensor = self.sensor
        return dict(method=method, condition=sampler.condition, first_pick=tap.first, complete=trace.snapshot(),
                    actuator_seed=int(case.actuator_seed), steps=trace.commands, success=bool(metrics["success"]),
                    in_target={arm: bool(metrics[color+"_in_target"]) for arm, color in ARMS.items()},
                    planner_rejection=self.controller.diagnostics.get("rejection"), arms=events.arms, readings=tap.readings,
                    _noise_draws=trace.noise_draws)

    def run(self, seed):
        runs = {method: self.episode(seed, method) for method in METHODS}
        comparisons = {method: compare_prefix(runs["reference"], runs[method], arm)
                       for method, arm in METHODS.items() if arm}
        for row in runs.values():
            row["all_noise_sha256"] = sha256(b"".join(row.pop("_noise_draws"))).hexdigest()
        return dict(seed=seed, strength=(0., .55, 1.)[seed%3], runs=runs, comparisons=comparisons)


def outcome(row, arm):
    close = row["arms"][arm]["close"] or {}
    lift = row["arms"][arm]["lift"] or {}
    return dict(reached=arm in row["first_pick"], close_both=bool(close.get("both_pads")),
                lift_verified=bool(lift.get("verified_lift")), in_target=row["in_target"][arm], success=row["success"])


def association(scenes, arm):
    """One reference observation per layout for each phase/clock/outcome cell."""
    groups = {}
    for scene in scenes:
        record = scene["runs"]["reference"]
        outcomes = outcome(record, arm)
        for phase in (1, 2):
            readings = [r for r in record["readings"][arm] if r["phase"] == phase]
            if not readings:
                continue
            for clock, sample in (("last_decision", readings[-1]),
                                  ("last_refresh", next(r for r in reversed(readings) if r["reading_age_steps"] == 0))):
                for label in ("close_both", "lift_verified", "in_target"):
                    key = f"phase{phase}/{clock}/{label}/{int(outcomes[label])}"
                    groups.setdefault(key, []).append(sample["error"])
    result = {}
    for key, group in groups.items():
        item = dict(layouts=len(group))
        for axis in ("jaw_mm", "across_mm", "up_mm", "norm_mm"):
            values = np.array([r[axis] for r in group if r[axis] is not None])
            item[axis] = None if not len(values) else dict(count=len(values), median_signed=float(np.median(values)),
                median_abs=float(np.median(abs(values))), p90_abs=float(np.quantile(abs(values), .9)))
        result[key] = item
    return result


def summarize(scenes):
    pairs = {}
    for method, arm in METHODS.items():
        if arm is None:
            continue
        valid = [s for s in scenes if s["comparisons"][method]["matched"]]
        metrics = {}
        for side in ARMS:
            paired = [(s["seed"], outcome(s["runs"]["reference"], side), outcome(s["runs"][method], side)) for s in valid]
            metrics[side] = {key: dict(reference=sum(r[key] for _, r, _ in paired),
                  oracle=sum(o[key] for _, _, o in paired), gained=[n for n, r, o in paired if not r[key] and o[key]],
                  lost=[n for n, r, o in paired if r[key] and not o[key]]) for key in
                  ("reached", "close_both", "lift_verified", "in_target", "success")}
        pairs[method] = dict(attempted=len(scenes), matched=len(valid),
            mismatched_seeds=[s["seed"] for s in scenes if not s["comparisons"][method]["matched"]], outcomes=metrics)
    return dict(layouts=len(scenes), pairs=pairs, reference_error_by_outcome={arm: association(scenes, arm) for arm in ARMS})


def protocol(root, args, seeds):
    from .vision import MetricSensor

    actor_path = (root / args.actor).resolve()
    _, meta = policy.load_actor(actor_path, task="sort", device="cpu")
    planner = root / "configs/policies/sort.json"
    if meta["planner_sha256"] != digest(planner):
        raise ValueError("Frozen actor does not match the installed Sort planner")
    domains = []
    config_paths = [root / path / "config.json" for path in args.sac_run]
    if meta["stage"] == "sac" and not config_paths:
        config_paths.append(actor_path.parent / "config.json")
    for path in config_paths:
        cfg = json.loads(path.read_bytes())
        if cfg["task"] != "sort":
            raise ValueError(f"Unexpected SAC task in {path}")
        domains.append((int(cfg["seed_start"]), int(cfg["seed_span"])))
    bc = root / args.bc_protocol if args.bc_protocol else actor_path.parent / "protocol.json"
    if bc.is_file():
        check_excluded(root, "sort", meta, bc, domains, seeds)
    elif meta["stage"] == "metric_nominal":
        sensor = MetricSensor(root, policy.detector_path(root, meta), device="cpu")
        if set(seeds) & (set(sensor.split_seeds["training"]) | set(sensor.split_seeds["validation"])):
            raise ValueError("Probe layouts overlap the fitted visual sensor")
        if any(lo <= s < lo+size for lo, size in domains for s in seeds):
            raise ValueError("Probe layouts overlap online training")
    else:
        raise ValueError("Supply --bc-protocol for this frozen actor's physical BC layout receipt")
    return dict(format=FORMAT, task="sort", seeds=seeds, noise_std_rad=args.noise, device=args.device,
        actor_sha256=digest(actor_path), stage=meta["stage"], bundle_sha256=meta["vision_sha256"],
        planner_sha256=meta["planner_sha256"], camera_stride=meta["camera_stride"],
        bc_protocol_sha256=digest(bc) if bc.is_file() else None, sac_layout_domains=[list(v) for v in domains],
        source_sha256=digest(__file__), intervention=dict(arms=METHODS, phases=[1, 2], field="wrist_rel_m",
            preserve=["predicted visibility", "front XY", "other arm/phase", "RGB observation cadence", "physical noise draw"]),
        units="Pre-command errors in mm, estimate minus truth. Each reading stores the unedited and consumed wrist offsets.",
        prefix="Exact joints, joint/cube velocities, cube poses, phase/tick, deployment RGB, commands and noisy execution "
               "through the selected arm's first pick reading, inclusive of its pre-command observation. "
               "If unreachable in both branches, compare the complete episode.")


_worker = None


def initialize(root, checkpoint, sha, device, noise):
    global _worker
    _worker = Worker(root, checkpoint, sha, device, noise)
    Finalize(_worker, _worker.sampler.env.close, exitpriority=10)


def run_seed(seed):
    return _worker.run(seed)


def read_completed(path, seed, protocol_hash):
    record = json.loads(path.read_bytes())
    if (record["seed"] != seed or record["protocol_sha256"] != protocol_hash or set(record["runs"]) != set(METHODS)
            or set(record["comparisons"]) != set(METHODS) - {"reference"}):
        raise ValueError(f"Stored scene does not match this probe: {path}")
    return record


def run(args):
    root = args.root.resolve()
    if min(args.count, args.seed_stride, args.workers) < 1 or args.first < 0 or not np.isfinite(args.noise) or args.noise < 0:
        raise ValueError("Expected positive layout count/stride/workers and nonnegative layout seeds and noise")
    seeds = [args.first + args.seed_stride * i for i in range(args.count)]
    contract = protocol(root, args, seeds)
    output = root / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != contract:
        raise ValueError(f"A different frozen protocol already owns {output}")
    if not manifest.exists():
        write_json(manifest, contract)
    fingerprint = digest(manifest)
    scenes = {}
    pending = []
    for seed in seeds:
        path = output / f"scene-{seed}.json"
        if path.exists():
            scenes[seed] = read_completed(path, seed, fingerprint)
        else:
            pending.append(seed)

    def publish(row):
        seed = row["seed"]
        row["protocol_sha256"] = fingerprint
        write_json(output / f"scene-{seed}.json", row)
        scenes[seed] = row
        print(json.dumps(dict(layout=seed, completed=len(scenes), total=len(seeds),
            matched={m: v["matched"] for m, v in row["comparisons"].items()},
            lift={name: [outcome(r, arm)["lift_verified"] for arm in ARMS] for name, r in row["runs"].items()},
            success={name:r["success"] for name, r in row["runs"].items()})), flush=True)

    options = (root, (root / args.actor).resolve(), contract["actor_sha256"], args.device, args.noise)
    if pending and args.workers == 1:
        worker = Worker(*options)
        try:
            for seed in pending:
                publish(worker.run(seed))
        finally:
            worker.sampler.env.close()
    elif pending:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=initialize, initargs=options) as pool:
            for result in as_completed([pool.submit(run_seed, seed) for seed in pending]):
                publish(result.result())
    report = summarize([scenes[s] for s in seeds])
    write_json(output / "summary.json", report)
    print(json.dumps(report["pairs"]), flush=True)
    if any(p["mismatched_seeds"] for p in report["pairs"].values()):
        raise RuntimeError("Unmatched pre-intervention traces; see saved scene fingerprints and excluded seeds")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bc-protocol", type=Path, help="Defaults to protocol.json adjoining the physical BC actor")
    parser.add_argument("--sac-run", type=Path, action="append", default=[], help="Exclude this SAC run's layout domain")
    parser.add_argument("--first", type=int, default=87_400_001)
    parser.add_argument("--count", type=int, default=36)
    parser.add_argument("--seed-stride", type=int, default=3)
    parser.add_argument("--noise", type=float, default=DEFAULT_ACTION_NOISE_STD_RAD)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
