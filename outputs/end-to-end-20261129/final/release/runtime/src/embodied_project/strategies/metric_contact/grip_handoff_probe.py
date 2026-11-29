"""Paired physical test of jaw-target continuity between close and lift. No weight updates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import comb
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX, DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.hybrid.training import HANDOFF_FRAMES, HANDOFF_M
from embodied_project.strategies.metric_contact import policy
from embodied_project.strategies.metric_contact.evaluate import AuditSampler, STRENGTHS
from embodied_project.strategies.metric_contact.teacher import PAD_POINTS
from embodied_project.strategies.tabletop.policy import PickPlacePolicy
from embodied_project.strategies.tabletop.prior import StackPolicy
from embodied_project.workspace import PROJECT_ROOT, write_json


METHOD = "previous_requested_jaw_as_lift_interpolation_origin_v1"
ARMS = {"lift": ("right",), "stack": ("right",), "sort": ("right", "left")}
_worker = None


def jaw_from_previous(original, start, target, previous, fraction):
    """Change one interpolation origin while preserving its clock and endpoint."""
    if not 0. <= fraction <= 1. or not np.isclose(original, start+fraction*(target-start), rtol=0, atol=2e-6):
        raise ValueError("The measured baseline command no longer matches the planner's jaw interpolation")
    if fraction == 1. or previous == start:
        return original
    return previous + fraction*(target-previous)


def grip_command(original, planner, phase, close, selected):
    if not phase or phase[0] != selected or phase[1] != 3 or "rejection" in planner.diagnostics:
        return original
    if close is None or close[0] != selected:
        raise ValueError("Lift did not immediately follow a complete close of the tested arm")
    if isinstance(planner, PickPlacePolicy):
        ramp = .76
    elif isinstance(planner, StackPolicy):
        ramp = planner.demo.ramp
    else:
        raise ValueError("Unsupported lift interpolation")
    arm, _, tick, duration = phase
    row = ARM_INDEX[arm]
    fraction = min(1., (tick+1)/(ramp*duration))
    changed = original.copy()
    changed[row, 5] = jaw_from_previous(original[row, 5], planner.start[5], planner.target[5], close[1], fraction)
    return changed


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _maximum(array):
    return float(np.max(np.abs(array), initial=0.))


def _limits(a, b, count):
    pose_a, pose_b = a["cube_pose"][:count], b["cube_pose"][:count]
    qa, qb = pose_a[..., 3:], pose_b[..., 3:]
    quat_diff = np.minimum(np.linalg.norm(qa-qb, axis=-1), np.linalg.norm(qa+qb, axis=-1))
    return {
        "requested_rad": (_maximum(a["requested"][:count]-b["requested"][:count]), 2e-5),
        "drive_target_rad": (_maximum(a["executed"][:count]-b["executed"][:count]), 2e-5),
        "measured_rad": (_maximum(a["q"][:count]-b["q"][:count]), 2e-4),
        "joint_velocity_rad_s": (_maximum(a["qvel"][:count]-b["qvel"][:count]), .02),
        "cube_position_m": (_maximum(np.linalg.norm(pose_a[..., :3]-pose_b[..., :3], axis=-1)), 1e-4),
        "quaternion_chord": (_maximum(quat_diff), .001),
        "linear_velocity_m_s": (_maximum(a["cube_velocity"][:count, :, :3]-b["cube_velocity"][:count, :, :3]), .002),
        "angular_velocity_rad_s": (_maximum(a["cube_velocity"][:count, :, 3:]-b["cube_velocity"][:count, :, 3:]), .02),
    }


def compare_prefix(a, b, arm):
    """Trace row zero is reset. Include the complete post-step state at the last close tick."""
    x, y = a["metadata"], b["metadata"]
    xa, ya = x["arms"][arm], y["arms"][arm]
    end_a = xa["first_lift_step"] if xa["first_lift_step"] is not None else x["steps"]+1
    end_b = ya["first_lift_step"] if ya["first_lift_step"] is not None else y["steps"]+1
    count = min(end_a, end_b)
    errors = _limits(a, b, count)
    common = min(len(a["noise"]), len(b["noise"]))
    noise = _maximum(a["noise"][:common]-b["noise"][:common])
    gates = dict(condition=x["condition"]["sha256"] == y["condition"]["sha256"],
                 scope=x["seed"] == y["seed"] and x["signature"] == y["signature"],
                 branch_step=end_a == end_b and xa["first_lift_step"] == ya["first_lift_step"],
                 close_step=xa["close_step"] == ya["close_step"],
                 phase=bool(np.array_equal(a["phase"][:count], b["phase"][:count])),
                 contacts=bool(np.array_equal(a["pads"][:count], b["pads"][:count])),
                 noise=noise <= 5e-7)
    same = all(gates.values()) and all(value <= limit for value, limit in errors.values())
    return dict(matched=same, through_step=count-1, gates=gates, common_noise_max_rad=noise,
                errors={k:v[0] for k,v in errors.items()}, limits={k:v[1] for k,v in errors.items()})


def _contact_impulses(scene, cubes, pad_links):
    impulses = np.zeros((len(cubes), 2))
    for contact in scene.get_contacts():
        a, b = (body.entity for body in contact.bodies)
        for cube_index, cube in enumerate(cubes):
            other = b if a == cube else a if b == cube else None
            pad_index = pad_links[cube_index].get(other)
            if pad_index is not None:
                sizes = (float(np.linalg.norm(p.impulse)) for p in contact.points)
                impulses[cube_index, pad_index] += sum(impulse for impulse in sizes if impulse > 1e-8)
    return impulses


def _read_state(sampler, physics, obs, arms, links, pad_indices):
    sim = sampler.env.unwrapped
    poses = [cube.get_pose() for cube in physics.cubes]
    cube_pose = np.stack([np.r_[pose.p, pose.q] for pose in poses])
    bottom = [pose.p[2]-sim.task_config.cube_half_size_m*np.abs(pose.to_transformation_matrix()[2, :3]).sum()
              for pose in poses]
    velocities = [np.r_[body.linear_velocity, body.angular_velocity] for body, *_ in sampler.physics]
    impulses = _contact_impulses(sim.scene, physics.cubes[:len(arms)], pad_indices)
    # A Stack branch tracks the red cube's right pads, while the green cube also stays in the physical prefix.
    pad_mid_relative = []
    for i, arm in enumerate(arms):
        transforms = [link.entity_pose.to_transformation_matrix() for link in links[arm]]
        midpoint = np.mean([(tf @ point)[:3] for tf, point in zip(transforms, PAD_POINTS.values(), strict=True)], axis=0)
        pad_mid_relative.append(transforms[0][:3, :3].T @ (cube_pose[i, :3]-midpoint))
    return dict(q=np.array(obs["joint_position"], copy=True), qvel=np.stack([sim.robots[arm].get_qvel() for arm in arms]),
                cube_pose=cube_pose, cube_velocity=velocities, bottom_m=bottom, impulses=impulses,
                pads=(impulses>0).sum(axis=1), cube_minus_pad_mid_local_m=pad_mid_relative)


def _leading_count(mask):
    first_false = np.flatnonzero(~mask)
    return int(first_false[0]) if len(first_false) else len(mask)


def arm_events(data, arm, index, task="lift"):
    phase = data["phase"]
    row = ARM_INDEX[arm]
    active = phase[:, 0] == row
    closes = np.flatnonzero(active & (phase[:, 1] == 2) & (phase[:, 2]+1 == phase[:, 3]))
    lifting = np.flatnonzero(active & (phase[:, 1] == 3))
    answer = dict(close_step=None, first_lift_step=None, close_two_pads=False, verified_5cm=False,
                  ever_verified_5cm=False, closed_then_lost_two_pads=False, closed_then_zero_pads=False)
    if len(closes):
        end = int(closes[0])
        answer.update(close_step=end, close_two_pads=bool(data["pads"][end, index] == 2),
                      close_target_rad=float(data["requested"][end, row, 5]), close_drive_rad=float(data["executed"][end, row, 5]),
                      close_measured_rad=float(data["q"][end, row, 5]),
                      close_two_pad_streak=_leading_count((data["pads"][1:end+1, index] == 2)[::-1]),
                      close_cube_minus_pad_mid_local_m=data["cube_minus_pad_mid_local_m"][end, index].tolist(),
                      close_pad_impulses_ns=data["impulses"][end, index].tolist())
    if not len(lifting):
        return answer
    first = int(lifting[0])
    answer["first_lift_step"] = first
    if not len(closes) or end != first-1:
        raise ValueError(f"Nonadjacent close/lift phases for {arm}")
    pads, heights = data["pads"][lifting, index], data["bottom_m"][lifting, index]
    above = (heights >= HANDOFF_M) & (pads == 2)
    losses = lifting[pads < 2] if answer["close_two_pads"] else []
    empty = lifting[pads == 0] if answer["close_two_pads"] else []
    crossed = np.flatnonzero(np.convolve(above.astype(int),np.ones(HANDOFF_FRAMES,int))[:len(above)] == HANDOFF_FRAMES)
    # A true carried-cube drop is separate from losing one finger before taking the cube off the table.
    fallen = lifting[crossed[0]+1:][heights[crossed[0]+1:] < .01] if len(crossed) else []
    lowering = np.flatnonzero(active & (phase[:,1] == 5)) if task != "lift" else []
    stop = int(lowering[0]) if len(lowering) else len(phase)
    carry = np.arange(int(lifting[crossed[0]])+1,stop) if len(crossed) else np.empty(0,int)
    detached = carry[data["pads"][carry,index] == 0]
    dropped = carry[(data["pads"][carry,index] == 0) & (data["bottom_m"][carry,index] < .01)]
    q_at_close = answer["close_measured_rad"]
    answer.update(first_target_rad=float(data["requested"][first, row, 5]),
                  first_drive_rad=float(data["executed"][first, row, 5]),
                  first_measured_rad=float(data["q"][first, row, 5]),
                  first_target_jump_rad=float(data["requested"][first, row, 5]-data["requested"][end, row, 5]),
                  first_drive_jump_rad=float(data["executed"][first, row, 5]-data["executed"][end, row, 5]),
                  first_measured_jump_rad=float(data["q"][first, row, 5]-q_at_close),
                  close_closing_error_rad=float(q_at_close-answer["close_drive_rad"]),
                  first_pre_step_closing_error_rad=float(q_at_close-data["executed"][first, row, 5]),
                  first_loss_of_two_pad_step=int(losses[0]) if len(losses) else None,
                  first_no_pad_step=int(empty[0]) if len(empty) else None,
                  closed_then_lost_two_pads=bool(len(losses)), closed_then_zero_pads=bool(len(empty)),
                  initial_two_pad_lift_ticks=int(losses[0]-first) if len(losses) else (len(lifting) if answer["close_two_pads"] else 0),
                  peak_lift_bottom_m=float(heights.max()), reached_5cm=bool((heights >= HANDOFF_M).any()),
                  ever_verified_5cm=bool(len(crossed)), verified_5cm=bool(len(above)>=HANDOFF_FRAMES and above[-HANDOFF_FRAMES:].all()),
                  verified_then_fell_below_1cm_during_lift=bool(len(fallen)), final_lift_bottom_m=float(heights[-1]),
                  first_detached_after_verified_before_lower_step=int(detached[0]) if len(detached) else None,
                  first_physical_drop_after_verified_before_lower_step=int(dropped[0]) if len(dropped) else None,
                  dropped_after_verified_before_lower=bool(len(dropped)))
    return answer


class Probe:
    def __init__(self, cfg, signature):
        self.cfg, self.signature = cfg, signature
        source = cfg.root / cfg.actor
        if digest(source) != signature["actor_sha256"]:
            raise ValueError("Frozen checkpoint changed")
        _, meta = policy.load_actor(source, task=cfg.task, device="cpu")
        self.sampler = AuditSampler(cfg.root, meta, cfg.device, .99, cfg.noise, 0., None)
        # Use the normal production loader including all checks on the vision bundle and planner.
        del self.sampler.policy, self.sampler.actor
        self.sampler.policy = policy.load_policy(cfg.root, source, device=cfg.device, task=cfg.task)
        sim = self.sampler.env.unwrapped
        self.arms = ARMS[cfg.task]
        self.links = {}
        self.pad_indices = []
        for arm in self.arms:
            by_name = {link.name:link for link in sim.robots[arm].articulation.links}
            self.links[arm] = [by_name[name] for name in PAD_POINTS]
            self.pad_indices.append({link.entity:i for i,link in enumerate(self.links[arm])})

    @torch.inference_mode()
    def run(self, seed, branch):
        sampler, frozen = self.sampler, self.sampler.policy
        case, physics, state, metrics = sampler.reset(seed)
        condition = dict(sampler.condition)
        condition["inertias"] = [np.asarray(body.inertia).tolist() for body, *_ in sampler.physics]
        initial = _read_state(sampler, physics, state, self.arms, self.links, self.pad_indices)
        q0 = initial["q"].copy()
        initial.update(phase=(-1,-1,-1,-1), nominal=q0, requested=q0, executed=q0, noise=np.zeros_like(q0))
        rows = [initial]
        closed = {}
        handoff_frames = 0
        planner = frozen.planner
        for step in range(1, sampler.env.unwrapped.max_episode_steps+1):
            phase = planner.motion_phase
            obs = sampler.observation(state, case)
            baseline = frozen(obs)
            close = closed.get(branch)
            command = grip_command(baseline, planner, phase, close, branch)
            if phase and phase[0] == branch and phase[1] == 3 and "rejection" not in planner.diagnostics:
                handoff_frames += 1
            if phase and phase[1] == 2 and phase[2]+1 == phase[3]:
                arm = phase[0]
                closed[arm] = (arm, float(command[ARM_INDEX[arm],5]))
            # PhysicsEpisode.step discards the executed drive target. Use its identical actuator→env step once.
            applied = physics.actuate(command)
            state, _, terminal, truncated, info = sampler.env.step(applied)
            state, metrics = physics.observe(state), info["task_metrics"]
            post = _read_state(sampler, physics, state, self.arms, self.links, self.pad_indices)
            post.update(phase=(ARM_INDEX[phase[0]], *phase[1:]) if phase else (-1,-1,-1,-1),
                        nominal=baseline, requested=command, executed=info["executed_target_joint_position"],
                        noise=applied-np.asarray(command,dtype=np.float32))
            rows.append(post)
            if terminal or truncated:
                break
        else:
            raise RuntimeError("Episode exceeded the official task horizon")
        data = {name:np.asarray([r[name] for r in rows],dtype=(np.int32 if name in ("phase","pads") else np.float32))
                for name in rows[0]}
        events = {arm:arm_events(data, arm, i, self.cfg.task) for i,arm in enumerate(self.arms)}
        meta = dict(signature=self.signature["sha256"], seed=seed, branch=branch, task=self.cfg.task,
                    strength=STRENGTHS[seed%3], condition=condition, steps=step, success=bool(metrics["success"]),
                    success_streak=int(metrics.get("success_streak",0)), handoff_frames=handoff_frames,
                    rejection=planner.diagnostics.get("rejection"), arms=events)
        data["metadata"] = meta
        return data

    def close(self):
        self.sampler.env.close()


def _path(cfg, seed, branch):
    return cfg.output / branch / f"scene-{seed:09d}.npz"


def _publish(path, data):
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        pending = Path(stream.name)
    try:
        arrays = {k:v for k,v in data.items() if k != "metadata"}
        with pending.open("wb") as stream:
            np.savez_compressed(stream, metadata=np.array(json.dumps(data["metadata"], allow_nan=False)), **arrays)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _load(path, signature, seed, branch):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"].item()))
        if (meta["signature"], meta["seed"], meta["branch"]) != (signature, seed, branch):
            raise ValueError(f"Wrong frozen actor/probe/branch in {path}")
        data = {k:archive[k] for k in archive.files if k != "metadata"}
    if not all(len(array) == meta["steps"]+1 for array in data.values()):
        raise ValueError(f"Incomplete physical trace in {path}")
    data["metadata"] = meta
    return data


def _initialize(cfg, signature):
    global _worker
    _worker = Probe(cfg, signature)
    Finalize(_worker, _worker.close, exitpriority=10)


def _run_seed(job):
    seed, branches = job
    cfg = _worker.cfg
    for branch in branches:
        path = _path(cfg, seed, branch)
        if not path.exists():
            _publish(path, _worker.run(seed, branch))
    return seed


def pair_result(ref, trial, arm):
    check = compare_prefix(ref, trial, arm)
    a, b = ref["metadata"], trial["metadata"]
    # Prove that the intervention itself modifies exactly the nominated jaw during phase 3.
    # Later raw planner outputs can change causally as new states are observed (especially on Sort).
    changes = np.abs(trial["requested"]-trial["nominal"])
    phase = trial["phase"]
    in_lift = (phase[:,0] == ARM_INDEX[arm]) & (phase[:,1] == 3)
    changes[in_lift,ARM_INDEX[arm],5] = 0.
    check["unexpected_intervention_max_rad"] = _maximum(changes)
    baseline_untouched = _maximum(ref["requested"]-ref["nominal"]) == 0.
    check["gates"]["only_selected_jaw_changed"] = check["unexpected_intervention_max_rad"] == 0. and baseline_untouched
    # Test the physical arm path on all common lift ticks, not just the close prefix.
    common = min(len(ref["phase"]), len(phase))
    left = ref["phase"][:common]
    together = in_lift[:common] & np.all(left == phase[:common], axis=1)
    arm_diff = np.abs(ref["requested"][:common][together]-trial["requested"][:common][together])
    arm_diff[:,ARM_INDEX[arm],5] = 0.
    check["other_lift_command_max_rad"] = _maximum(arm_diff)
    check["gates"]["other_lift_commands"] = check["other_lift_command_max_rad"] <= 2e-5
    check["gates"]["inertia"] = bool(np.allclose(a["condition"]["inertias"],b["condition"]["inertias"],atol=1e-9,rtol=0))
    check["matched"] = bool(check["matched"] and all(check["gates"].values()))
    return dict(seed=a["seed"], strength=a["strength"], arm=arm, matched=check["matched"], prefix=check,
                exercised=b["handoff_frames"]>0, reference_success=a["success"], intervention_success=b["success"],
                reference=a["arms"][arm], intervention=b["arms"][arm],
                reference_all_arms=a["arms"], intervention_all_arms=b["arms"])


def _paired(before, after, seeds):
    gained = [s for s,x,y in zip(seeds,before,after,strict=True) if y and not x]
    lost = [s for s,x,y in zip(seeds,before,after,strict=True) if x and not y]
    discordant = len(gained)+len(lost)
    tail = sum(comb(discordant,i) for i in range(min(len(gained),len(lost))+1))
    return dict(n=len(seeds),reference=sum(before),intervention=sum(after),gained=gained,lost=lost,
                delta=len(gained)-len(lost),two_sided_mcnemar_exact=float(min(1.,2*tail/(2**discordant))))


def _percentiles(values):
    return dict(n=len(values), median=float(np.median(values)) if values else None,
                p90=float(np.percentile(values,90)) if values else None)


def summarize(rows):
    matched = [r for r in rows if r["matched"]]
    seeds = [r["seed"] for r in matched]
    eligible = [r for r in matched if r["exercised"] and r["reference"]["close_two_pads"]]
    outcomes = {field:_paired([r["reference"][field] for r in eligible],
                               [r["intervention"][field] for r in eligible],[r["seed"] for r in eligible])
                for field in ("closed_then_lost_two_pads","closed_then_zero_pads","ever_verified_5cm","verified_5cm",
                              "verified_then_fell_below_1cm_during_lift","dropped_after_verified_before_lower")}
    jump = {arm:{key:_percentiles([r[arm][key] for r in eligible])
                 for key in ("first_target_jump_rad","first_drive_jump_rad","first_measured_jump_rad",
                             "first_pre_step_closing_error_rad","peak_lift_bottom_m")}
            for arm in ("reference","intervention")}
    return dict(layouts=len(rows), matched=len(matched), mismatches=[r["seed"] for r in rows if not r["matched"]],
                exercised=sum(r["exercised"] for r in matched), close_two_pads_exercised=len(eligible),
                official_success_all_matched=_paired([r["reference_success"] for r in matched],
                    [r["intervention_success"] for r in matched],seeds),
                official_success_if_two_at_close=_paired([r["reference_success"] for r in eligible],
                    [r["intervention_success"] for r in eligible],[r["seed"] for r in eligible]),
                physical_if_two_at_close=outcomes, handoff_if_two_at_close=jump)


def _check_exclusions(seeds, receipts):
    keys = ("development", "previously_exposed_layouts", "independent_strong", "independent_course",
            "seeds", "training_seeds", "validation_seeds", "blind_monitor_seeds", "course_seeds")
    for path in receipts:
        receipt = _read_json(path)
        exposed = {s for k in keys for s in receipt.get(k,[]) if isinstance(s,int)}
        overlap = set(seeds) & exposed
        for start, size in receipt.get("training_seed_domains",[]):
            overlap.update(s for s in seeds if start <= s < start+size)
        if overlap:
            raise ValueError(f"Probe seeds overlap {path}: {sorted(overlap)[:5]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--task", choices=ARMS, default="lift")
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("right","left"), help="Test one arm; Sort defaults to separate right/left interventions")
    parser.add_argument("--first", type=int, default=56_800_001)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--seed-stride", type=int, default=3)
    parser.add_argument("--noise", type=float, default=DEFAULT_ACTION_NOISE_STD_RAD)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--exclude-protocol", type=Path, action="append", default=[])
    cfg = parser.parse_args()
    if (min(cfg.workers,cfg.count,cfg.seed_stride) < 1 or cfg.first < 0 or not np.isfinite(cfg.noise)
            or cfg.noise < 0 or (cfg.arm and cfg.arm not in ARMS[cfg.task])):
        parser.error("Invalid seed, schedule, execution noise, or test arm")
    cfg.root = cfg.root.resolve()
    cfg.output = cfg.root/cfg.output
    cfg.output.mkdir(parents=True,exist_ok=True)
    source = cfg.root/cfg.actor
    _, meta = policy.load_actor(source,task=cfg.task,device="cpu")
    if digest(cfg.root/f"configs/policies/{cfg.task}.json") != meta["planner_sha256"]:
        parser.error("Frozen planner parameters do not match the checkpoint")
    bundle = policy.detector_path(cfg.root,meta)
    tests = (cfg.arm,) if cfg.arm else ARMS[cfg.task]
    branches = ("reference", *tests)
    seeds = [cfg.first+i*cfg.seed_stride for i in range(cfg.count)]
    receipts = [cfg.root/path for path in cfg.exclude_protocol]
    _check_exclusions(seeds, receipts)
    signature = dict(method=METHOD,task=cfg.task,source_sha256=digest(__file__),actor_sha256=digest(source),
                     vision_sha256=digest(bundle),planner_sha256=meta["planner_sha256"],camera_stride=meta["camera_stride"],
                     scope="Change only the pre-noise jaw-target interpolation origin during phase 3 of one arm",
                     before="Previous close requested command is read before actuator noise and URDF clipping",
                     recording="Trace index 0 is reset with placeholder command = measured q; index t is post step t. Arm grip indices: right(red), then left(green) for Sort. Joint commands use canonical left/right order.",
                     physical_drop="After 3 consecutive two-pad ticks at 50mm, cube below 10mm with zero pads, before intentional lowering (or end for Lift)",
                     device=cfg.device,noise_rad=cfg.noise,first=cfg.first,stride=cfg.seed_stride,arms=list(tests),
                     exclusion_receipts=[digest(path) for path in receipts])
    signature["sha256"] = sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    manifest = cfg.output/"protocol.json"
    if manifest.exists() and _read_json(manifest) != signature:
        parser.error("This output contains a different frozen probe protocol")
    write_json(manifest,signature)
    for branch in branches:
        (cfg.output/branch).mkdir(exist_ok=True)
    (cfg.output/"pairs").mkdir(exist_ok=True)
    pending = [(s,[b for b in branches if not _path(cfg,s,b).exists()]) for s in seeds]
    pending = [item for item in pending if item[1]]
    if pending:
        if cfg.workers == 1:
            _initialize(cfg,signature)
            try:
                for job in pending:
                    print(json.dumps({"completed_seed":_run_seed(job)}),flush=True)
            finally:
                _worker.close()
        else:
            with ProcessPoolExecutor(cfg.workers,mp_context=get_context("spawn"),initializer=_initialize,
                                     initargs=(cfg,signature)) as pool:
                for s in pool.map(_run_seed,pending):
                    print(json.dumps({"completed_seed":s}),flush=True)
    rows = {arm:[] for arm in tests}
    for s in seeds:
        ref = _load(_path(cfg,s,"reference"),signature["sha256"],s,"reference")
        for arm in tests:
            trial = _load(_path(cfg,s,arm),signature["sha256"],s,arm)
            row = pair_result(ref,trial,arm)
            rows[arm].append(row)
            write_json(cfg.output/"pairs"/f"scene-{s:09d}-{arm}.json",row)
    summaries = {arm:summarize(group) for arm,group in rows.items()}
    report = dict(signature=signature["sha256"],task=cfg.task,actor_sha256=signature["actor_sha256"],
                  seeds=seeds,arms=summaries,by_strength={arm:{str(x):summarize([r for r in group if r["strength"]==x])
                      for x in STRENGTHS if any(r["strength"]==x for r in group)} for arm,group in rows.items()})
    write_json(cfg.output/"summary.json",report)
    print(json.dumps(summaries,allow_nan=False),flush=True)
    if any(part["mismatches"] for part in summaries.values()):
        raise SystemExit("Some paired prefixes failed physical matching; inspect pairs and summary.json")


if __name__ == "__main__":
    main()
