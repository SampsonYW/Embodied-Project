"""Fit the metric policy's residual readout using paired nominal and expert physical episodes."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.conventions import ARM_INDEX, JOINT_NAMES
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.control.simulation import sample_case
from embodied_project.strategies.hybrid import training as physics
from embodied_project.strategies.hybrid.rollouts import carried_arms
from embodied_project.strategies.neural_contact.local_imitation import pack
from embodied_project.strategies.neural_contact.sampler import MotionClock, contacting_pads
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import feedback as stage_control, imitation, policy, teacher


FIELDS = ("obs", "actions", "raw_delta_rad", "seed", "arm", "phase", "nominal_rad", "issued_rad", "measured_rad")
ZERO = np.zeros(6, dtype=np.float32)
EPS_RAD = 1e-5
SPLITS = {"train": "training_seeds", "validation": "validation_seeds"}


def read_json(path):
    return json.loads(path.read_bytes())


def tag(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


class NominalRollout:
    """Record the ordinary zero-residual policy. Physics is read only for the offline handshake."""

    def __init__(self, student, seed):
        self.student = student
        self.seed = seed
        self.rows = []
        self.streak = Counter()
        self.certified = set()
        self.clock = MotionClock(student.task)
        self.discarded_by_arm = Counter()

    @property
    def discarded(self):
        return sum(self.discarded_by_arm.values())

    @property
    def last_motion_phase(self):
        return self.clock.phase

    @property
    def last_restarted_arms(self):
        return self.clock.restarted

    @property
    def planner(self):
        return self.student.planner

    @property
    def required_cameras(self):
        return self.student.required_cameras

    @property
    def diagnostics(self):
        return self.student.diagnostics

    def bind(self, sim):
        self.sim = sim
        self.pads = {arm: {link.entity for link in robot.articulation.links if link.name in physics.PAD_LINKS}
                     for arm, robot in sim.robots.items()}
        if any(len(pads) != 2 for pads in self.pads.values()):
            raise ValueError("Expected two physical gripper pads per arm")

    def __call__(self, observation):
        # Match PhysicalExpert's pre-command two-finger sample and trial's separate post-command handoff.
        decision = self.clock.prepare(self.student, observation)
        phase = self.clock.phase
        for arm in self.clock.restarted:
            self.discarded_by_arm[arm] += teacher.discard_arm_rows(self.rows, 4, ARM_INDEX[arm])
            self.streak.pop(arm, None)
            self.certified.discard(arm)
        if phase and phase[1] == 3:
            arm = phase[0]
            cube = self.sim.red_cube if arm == "right" else self.sim.green_cube
            pose = cube.get_pose().to_transformation_matrix()
            bottom = pose[2, 3] - self.sim.task_config.cube_half_size_m * np.abs(pose[2, :3]).sum()
            held = bottom >= physics.HANDOFF_M and contacting_pads(self.sim, cube, self.pads[arm]) == 2
            self.streak[arm] = self.streak[arm] + 1 if held else 0
            if self.streak[arm] >= physics.HANDOFF_FRAMES:
                self.certified.add(arm)
        if decision is None:
            return self.student.act(observation)
        commands = self.student.act(observation, action=ZERO)
        row = ARM_INDEX[decision.arm]
        if not np.array_equal(commands[row], decision.nominal):
            raise ValueError("The zero residual changed the deployed command")
        self.rows.append((decision.window.copy(), ZERO, ZERO, self.seed, row, decision.phase,
                          decision.nominal.copy(), commands[row].copy(), decision.measured.copy()))
        return commands


def nominal_episode(student, seed, noise, stopped):
    student.reset()
    rollout = NominalRollout(student, seed)
    info = physics.trial(student.task, rollout, seed, noise, stopped, on_reset=rollout.bind, handoff_pads=2)
    if info is None:
        raise InterruptedError("Paired collection stopped")
    info["verified_arms"] = sorted(set(carried_arms(student.task, info)) & rollout.certified)
    info["discarded_pre_retry_ticks"] = rollout.discarded
    info["discarded_pre_retry_ticks_by_arm"] = dict(rollout.discarded_by_arm)
    info["retries_by_arm"] = dict(rollout.clock.retries)
    return info, pack(rollout.rows, physical=True) if rollout.rows else {}


def evidence(task, seed, info, rows):
    if (info["seed"] != seed or info.get("partial") or int(info["steps"]) <= 0
            or not isinstance(info["success"], bool)):
        raise ValueError(f"Incomplete or mismatched outcome for layout {seed}")
    verified = sorted(info["verified_arms"])
    arms = TASKS[task].arms
    if not set(verified).issubset(set(arms) & set(carried_arms(task, info))):
        raise ValueError(f"Inconsistent double-contact evidence for layout {seed}")
    n = len(rows["seed"]) if rows else 0
    if n:
        expected = dict(obs=(n,policy.HISTORY,policy.FRAME_SIZE), seed=(n,), arm=(n,), phase=(n,))
        if (any(rows[k].shape != expected.get(k, (n,6)) or not np.isfinite(rows[k]).all() for k in FIELDS)
                or np.any(rows["seed"] != seed) or np.any(np.abs(rows["actions"]) > 1.00001)
                or not np.isin(rows["arm"], [ARM_INDEX[a] for a in arms]).all()
                or not np.isin(rows["phase"], teacher.PHASES[task]).all()):
            raise ValueError(f"Invalid physical rows for layout {seed}")
        np.testing.assert_allclose(policy.decode_action(rows["nominal_rad"], rows["actions"]),
                                   rows["issued_rad"], atol=2e-6, rtol=0)
        np.testing.assert_allclose(policy.encode_action(rows["nominal_rad"], rows["issued_rad"]),
                                   rows["actions"], atol=7e-6, rtol=0)
    counts = (np.sum(np.abs(rows["issued_rad"]-rows["nominal_rad"]) > EPS_RAD, axis=0)
              if n else np.zeros(6, dtype=int))
    return dict(success=info["success"], steps=info["steps"], verified_arms=verified, handoff_held=info["handoff_held"],
                retry_issued=bool(info.get("retry_issued") or any(info.get("retries_by_arm", {}).values())),
                retries_by_arm=info.get("retries_by_arm", {}),
                discarded_pre_retry_ticks=info.get("discarded_pre_retry_ticks", 0),
                discarded_pre_retry_ticks_by_arm=info.get("discarded_pre_retry_ticks_by_arm", {}),
                verified_success=info["success"] and set(verified) == set(arms),
                observed_rows=n, nonzero_ticks_by_axis=counts.tolist(), red_in_target=info.get("red_in_target"),
                green_in_target=info.get("green_in_target"), stack_supported=info.get("supported"))


def choose(nominal, expert):
    if nominal["verified_success"] and nominal["observed_rows"]:
        return "nominal"
    if not nominal["success"] and expert["verified_success"] and any(expert["nonzero_ticks_by_axis"]):
        return "rescue"
    return "unused"


_student = None


def init_worker(root, task, bundle, device, stride, feedback=None, retry_monitor_sha256=None):
    global _student
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    controls=stage_control.control_fields(task,{},feedback,retry_monitor_sha256=retry_monitor_sha256)
    _student = policy.build_policy(root, task, policy.LocalActor(), bundle, device, stride, **controls)


def collect(job):
    split, seed, cached, destination, teacher_signature, contract, noise, stop = job
    if stop.is_file():
        raise InterruptedError("Paired collection stopped")
    if cached and cached.is_file():
        with np.load(cached, allow_pickle=False) as data:
            if (str(data["signature"].item()) != teacher_signature or int(data["layout"].item()) != seed
                    or str(data["split"].item()) != split):
                raise ValueError(f"Source teacher scene provenance differs at {cached}")
            ei = json.loads(str(data["info"].item()))
            e = {key:data[key] for key in FIELDS} if ei["qualified_ticks"] else {}
            if ei["qualified_ticks"] != (len(e["seed"]) if e else 0):
                raise ValueError(f"Source teacher scene length differs at {cached}")
        teacher_origin = {"method":"source_scene", "sha256":digest(cached)}
    else:
        ei, rows = teacher.demonstrated_episode(_student, seed, noise, stop.is_file)
        e = pack(rows, physical=True) if rows else {}
        teacher_origin = {"method":"fresh_replay"}
    ni, n = nominal_episode(_student, seed, noise, stop.is_file)
    task = _student.task
    nominal, expert = evidence(task, seed, ni, n), evidence(task, seed, ei, e)
    if any(nominal["nonzero_ticks_by_axis"]):
        raise ValueError("Nominal rollout issued a physical correction")
    selected = choose(nominal, expert)
    strength = (0., .55, 1.)[seed % 3]
    case = sample_case(task, np.random.default_rng(seed), strength)
    record = dict(split=split, seed=seed, strength=strength, env_reset_seed=seed, actuator_seed=case.actuator_seed,
                  actuator_std_rad=noise, expert_source=teacher_origin, nominal=nominal, expert=expert, selected=selected)
    arrays = n if selected == "nominal" else e if selected == "rescue" else {}
    imitation.atomic_npz(destination, dict(arrays, record=json.dumps(record), contract=contract))
    return split, seed, selected


def make_splits(args, source):
    original = {s:list(source[k]) for s,k in SPLITS.items()}
    if any(len(set(v)) != len(v) for v in original.values()) or set(original["train"]) & set(original["validation"]):
        raise ValueError("Source protocol repeats a layout within or across splits")
    result = {}
    for split in SPLITS:
        limit = getattr(args, split + "_count")
        if limit is not None and not 1 <= limit <= len(original[split]):
            raise ValueError(f"Invalid {split} count")
        result[split] = original[split][:limit]
        for first, count in getattr(args, "extra_"+split):
            if first < 0 or count < 1:
                raise ValueError("Extra layout ranges need a nonnegative first and positive count")
            extra = list(range(first, first+count))
            if set(extra) & (set(original["train"]) | set(original["validation"]) | set(result[split])):
                raise ValueError("Extra layouts overlap a previous source or paired range")
            result[split].extend(extra)
    if set(result["train"]) & set(result["validation"]):
        raise ValueError("Physical training and validation layouts overlap")
    return result


def summarize(rows, task):
    report = {"layouts":len(rows), "nominal_successes":0, "expert_successes":0,
              "nominal_verified_successes":0, "expert_verified_successes":0,
              "both_win":0, "nominal_only":0, "expert_only":0, "both_fail":0,
              "selected":{"nominal":0, "rescue":0, "unused":0},
              "double_contact_by_arm":{k:dict.fromkeys(TASKS[task].arms, 0) for k in ("nominal","expert")},
              "rescued_seeds":[], "selected_expert_nonzero_ticks_by_axis":[0]*6}
    for row in rows:
        n, e, selected = row["nominal"], row["expert"], row["selected"]
        result = ("both_win" if e["success"] else "nominal_only") if n["success"] else (
            "expert_only" if e["success"] else "both_fail")
        report[result] += 1
        report["selected"][selected] += 1
        for side in ("nominal", "expert"):
            report[side+"_successes"] += int(row[side]["success"])
            report[side+"_verified_successes"] += int(row[side]["verified_success"])
            for arm in row[side]["verified_arms"]:
                report["double_contact_by_arm"][side][arm] += 1
        if selected == "rescue":
            report["rescued_seeds"].append(row["seed"])
            report["selected_expert_nonzero_ticks_by_axis"] = [
                x+y for x,y in zip(report["selected_expert_nonzero_ticks_by_axis"], e["nonzero_ticks_by_axis"], strict=True)]
    return report


def summarize_pairs(paths, task, contract, out):
    records, pieces = [], {s:[] for s in SPLITS}
    for split, seed, scene in paths:
        with np.load(scene, allow_pickle=False) as data:
            rec = json.loads(str(data["record"].item()))
            if (str(data["contract"].item()) != contract or rec["seed"] != seed or rec["split"] != split
                    or rec["selected"] != choose(rec["nominal"],rec["expert"])):
                raise ValueError(f"Paired cache differs from this experiment at {scene}")
            records.append(rec)
            if rec["selected"] != "unused":
                part = {k:data[k] for k in FIELDS}
                if not len(part["seed"]) or not np.all(part["seed"] == seed):
                    raise ValueError(f"Paired cache labels belong to a different layout at {scene}")
                part["rescue"] = np.full(len(part["seed"]), rec["selected"] == "rescue")
                pieces[split].append(part)
    with (out/"paired_outcomes.jsonl").open("w", encoding="utf-8") as log:
        for row in records:
            print(json.dumps(row), file=log)
    report = {}
    for split in SPLITS:
        part = [r for r in records if r["split"]==split]
        report[split] = dict(all=summarize(part, task), by_strength={
            str(s):summarize([r for r in part if r["strength"]==s], task) for s in (0., .55, 1.)})
    write_json(out/"paired_summary.json", report)
    return {s:{k:np.concatenate([g[k] for g in v]) for k in v[0]} if v else {} for s,v in pieces.items()}, report


def sample_weights(group, rescue_share):
    """Set the branch mass, then equalize layouts and their active arm/phase groups."""
    if not 0 < rescue_share < 1:
        raise ValueError("Expected a rescue share strictly between zero and one")
    weights = np.zeros(len(group["seed"]), dtype=np.float64)
    rescue = group["rescue"]
    present = np.unique(rescue)
    for kind in present:
        seeds = np.unique(group["seed"][rescue == kind])
        mass = (rescue_share if kind else 1-rescue_share) if len(present)==2 else 1.
        for seed in seeds:
            ids = np.flatnonzero((rescue == kind) & (group["seed"] == seed))
            _, unit, counts = np.unique(np.stack([group["arm"][ids], group["phase"][ids]], axis=1),
                                        axis=0, return_inverse=True, return_counts=True)
            weights[ids] = mass / (len(seeds) * len(counts) * counts[unit])
    if not np.isclose(weights.sum(), 1) or np.any(weights<=0):
        raise ValueError("Invalid paired supervision weights")
    return weights


def anchor_repetitions(weights):
    """Encode the weighted physical population for the existing uniformly sampled SAC anchor."""
    count = max(len(weights), int(np.ceil(1./weights.min())))
    quotas = count * weights
    repeats = np.floor(quotas + 1e-12).astype(np.int64)
    remaining = count-int(repeats.sum())
    if remaining:
        largest = np.argsort(-(quotas-repeats), kind="stable")[:remaining]
        repeats[largest] += 1
    if np.any(repeats < 1) or repeats.sum() != count:
        raise ValueError("Balanced SAC cache lost an executed physical row")
    return repeats


def frozen_hash(actor):
    fingerprint = sha256()
    for key, tensor in actor.state_dict().items():
        if not key.startswith("mean."):
            fingerprint.update(key.encode())
            fingerprint.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


def head_fit(actor, groups, options, device, out):
    actor.to(device).eval()
    actor.requires_grad_(False)
    actor.mean.requires_grad_(True)
    frozen = frozen_hash(actor)
    embedded, actions, weight = {}, {}, {}
    with torch.no_grad():
        for split, group in groups.items():
            features = []
            for batch in torch.as_tensor(group["obs"]).split(512):
                _, state = actor.memory(actor.fusion(batch.to(device)))
                features.append(state[-1])
            embedded[split] = torch.cat(features)
            actions[split] = torch.as_tensor(group["actions"], device=device)
            weight[split] = torch.as_tensor(group["sample_weight"], dtype=torch.float32, device=device)
    rng = np.random.default_rng(options.seed)
    optimizer = torch.optim.AdamW(actor.mean.parameters(), lr=options.lr, weight_decay=.0001)
    n = len(actions["train"])
    use_validation = len(np.unique(groups["validation"]["rescue"])) == 2
    best_score, chosen_epoch, best = float("inf"), None, None
    history = []
    for epoch in range(1, options.epochs+1):
        shuffled = rng.permutation(n)
        for start in range(0,n,options.batch_size):
            ids = torch.as_tensor(shuffled[start:start+options.batch_size], device=device)
            prediction = actor.mean(embedded["train"][ids]).tanh()
            loss_per_row = F.smooth_l1_loss(prediction, actions["train"][ids], reduction="none", beta=.1).mean(1)
            loss = (loss_per_row*weight["train"][ids]).sum()*n/len(ids)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            errors = (actor.mean(embedded["validation"]).tanh()-actions["validation"]).abs().mean(1)
            score = float(torch.dot(errors, weight["validation"]).item())
        if not np.isfinite(score):
            raise ValueError("Non-finite paired imitation validation loss")
        history.append(dict(epoch=epoch, validation_normalized_mae=score))
        if (use_validation and score < best_score) or (not use_validation and epoch == options.epochs):
            best_score, chosen_epoch = score, epoch
            best = {k:v.detach().clone() for k,v in actor.mean.state_dict().items()}
    actor.mean.load_state_dict(best)
    if frozen_hash(actor) != frozen:
        raise ValueError("The real encoder or stochastic exploration head changed during physical BC")
    report = {}
    with torch.no_grad():
        for split, group in groups.items():
            pred = actor.mean(embedded[split]).tanh().cpu().numpy()
            error = np.abs(policy.decode_action(group["nominal_rad"], pred)-group["issued_rad"])
            zero = np.abs(group["issued_rad"]-group["nominal_rad"])
            report[split] = {}
            for k, name in ((False,"nominal"),(True,"rescue")):
                take = group["rescue"] == k
                if not take.any():
                    report[split][name] = dict(layouts=0, ticks=0)
                    continue
                w = group["sample_weight"][take]
                report[split][name] = dict(layouts=len(np.unique(group["seed"][take])), ticks=int(take.sum()),
                    fitting_mass=float(w.sum()), policy_mae_by_joint_rad=np.average(error[take],axis=0,weights=w).tolist(),
                    zero_mae_by_joint_rad=np.average(zero[take],axis=0,weights=w).tolist(),
                    nonzero_label_ticks_by_axis=(zero[take] > EPS_RAD).sum(0).tolist())
    return dict(selection="balanced validation MAE" if use_validation else "fixed last epoch; validation lacks a branch",
                selected_epoch=chosen_epoch, selected_validation_normalized_mae=best_score,
                frozen_non_mean_tensors_sha256=frozen, trained_tensors=["mean.weight","mean.bias"],
                epoch_history=history, by_source=report)


def run(args):
    root = args.root.resolve()
    source, out = (root/args.source).resolve(), (root/args.output).resolve()
    if source == out or out.is_relative_to(source):
        raise ValueError("Choose a new paired output directory outside the source BC run")
    if not (0 < args.rescue_share < 1 and args.min_rescues >= 1 and args.workers >= 1 and args.epochs >= 1
            and args.batch_size >= 1 and np.isfinite(args.lr) and args.lr > 0 and args.seed >= 0):
        raise ValueError("Invalid paired imitation data or fitting schedule")
    src_protocol = source/"protocol.json"
    old = read_json(src_protocol)
    prior, nominal_path = source/"real_encoder.pt", source/"nominal.pt"
    source_hashes = {name:digest(source/name) for name in ("protocol.json","real_encoder.pt","real_prior.json","nominal.pt")}
    for name in ("bc.pt", "fit.json"):
        if (source/name).is_file():
            source_hashes[name] = digest(source/name)
    if "fit.json" in source_hashes:
        receipt = read_json(source/"fit.json")
        for key,name in (("actor_sha256","bc.pt"),("nominal_sha256","nominal.pt"),("protocol_sha256","protocol.json"),
                         ("parent_sha256","real_encoder.pt")):
            if receipt.get(key) != source_hashes.get(name):
                raise ValueError(f"Source BC receipt does not match {name}")
    real = read_json(source/"real_prior.json")
    if (real.get("checkpoint_sha256") != source_hashes["real_encoder.pt"] or real.get("head_discarded") is not True
            or real.get("data",{}).get("task") != args.task
            or real["data"].get("action_contract") != "eai_auxiliary_measured_delta_v1"):
        raise ValueError("Expected a fingerprinted, task-matched real EAI encoder")
    actor, meta = policy.load_actor(prior, task=args.task)
    reference, ref_meta = policy.load_actor(nominal_path, task=args.task, vision_sha256=meta["vision_sha256"])
    shared = ("task","camera_stride","vision_sha256","planner_sha256")
    if (meta["stage"] != "eai_metric_encoder_zero_residual" or ref_meta["stage"] != "metric_nominal"
            or meta["parent_sha256"] != source_hashes["nominal.pt"] or old["action_contract"] != policy.FORMAT
            or any(meta[k] != old[k] or ref_meta[k] != meta[k] for k in shared)
            or real["data"]["vision_sha256"] != meta["vision_sha256"] or real["data"]["camera_stride"] != meta["camera_stride"]
            or not np.array_equal(np.asarray(old["action_limits_rad"], dtype=np.float32),policy.LOCAL_LIMITS)
            or any(torch.count_nonzero(p).item() for m in (actor,reference) for p in m.mean.parameters())
            or digest(root/f"configs/policies/{args.task}.json") != meta["planner_sha256"]):
        raise ValueError("The source metric encoder, nominal actor, planner or data contract differs")
    source_feedback = stage_control.settings(args.task, old.get("feedback"))
    source_pin=stage_control.recorded_retry_fingerprint(old)
    ref_pin=stage_control.recorded_retry_fingerprint(ref_meta)
    if (stage_control.settings(args.task, ref_meta.get("feedback")) != source_feedback
            or (ref_pin is not None and source_pin is not None and ref_pin!=source_pin)):
        raise ValueError("Source nominal checkpoint and its physical rollout use different feedback")
    requested = getattr(args, "feedback", None)
    physical_feedback = imitation.feedback_contract(args.task,requested,getattr(args,"retry_monitor_sha256",None),source=old)
    active = physical_feedback["feedback"]
    actor_controls={k:v for k,v in physical_feedback.items() if k!="retry_qualification"}
    teacher_sha = digest(teacher.__file__)
    same_controller = stage_control.same_recorded_controls(physical_feedback,old)
    reuse_expert = (not args.rerun_expert and same_controller and old["teacher"] == teacher.METHOD
                    and old["teacher_sha256"] == teacher_sha and old.get("retry_qualification") == physical_feedback.get("retry_qualification"))
    bundle = policy.detector_path(root, meta, args.bundle).resolve()
    splits = make_splits(args, old)
    noise = float(old["noise_std_rad"])
    if noise < 0 or not np.isfinite(noise):
        raise ValueError("Invalid actuator noise in source protocol")
    fingerprints = dict(source=source_hashes, teacher=teacher_sha, trial=digest(physics.__file__),
                        metric_policy=digest(policy.__file__), paired_collector=digest(__file__),
                        bundle=meta["vision_sha256"], planner=meta["planner_sha256"])
    protocol = dict(old, training_seeds=splits["train"], validation_seeds=splits["validation"],
                    teacher=teacher.METHOD, teacher_sha256=teacher_sha,
                    paired_method="verified_successful_nominal_or_expert_rescue_v1", fingerprints=fingerprints,
                    cached_expert_allowed=reuse_expert, collector_device=args.collector_device,
                    disturbance_strengths=[0.,.55,1.], actuators="common seed and std; no policy sampling",
                    paired_reset="same hybrid.training.trial, explicit env.reset(seed), seeded camera/mass/friction/noise",
                    contact_rule="two pads at >=50mm for three pre-command ticks and three post-command ticks ending at handoff",
                    training_target="zero on successful verified nominal state; expert on verified full rescue only")
    protocol.pop("retry_qualification", None)
    protocol.pop("retry_monitor_sha256", None)
    protocol.update(physical_feedback)
    contract = tag(protocol)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"bc.pt").exists() or (out/"fit.json").exists():
        raise FileExistsError(f"Fitted actor already exists at {out}")
    if (out/"protocol.json").is_file():
        if read_json(out/"protocol.json") != protocol:
            raise ValueError("Output belongs to a different paired experiment")
    elif any(out.iterdir()):
        raise ValueError("Choose a new or compatible paired output directory")
    else:
        write_json(out/"protocol.json", protocol)
    teacher_signature = json.dumps({k:v for k,v in old.items() if k not in SPLITS.values()}, sort_keys=True)
    jobs, paths = [], []
    for split, seeds in splits.items():
        sub = out/"paired"/split
        sub.mkdir(parents=True, exist_ok=True)
        originals = set(old[SPLITS[split]])
        for seed in seeds:
            scene = sub/f"scene-{seed}.npz"
            paths.append((split, seed, scene))
            if not scene.is_file():
                cached = source/"teacher"/split/scene.name if seed in originals and reuse_expert else None
                jobs.append((split, seed, cached, scene, teacher_signature, contract, noise, out/"stop.request"))
    if jobs:
        setup = (root, args.task, bundle, args.collector_device, meta["camera_stride"], active,actor_controls.get("retry_monitor_sha256"))
        context = (ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=init_worker, initargs=setup)
                   if args.workers > 1 else nullcontext())
        with context as pool:
            if pool is None:
                init_worker(*setup)
            completed = pool.map(collect,jobs) if pool is not None else map(collect,jobs)
            for i,(split,seed,chosen) in enumerate(completed,1):
                print(json.dumps(dict(completed=i,total=len(jobs),split=split,seed=seed,selected=chosen)),flush=True)
    groups, outcomes = summarize_pairs(paths,args.task,contract,out)
    if args.collect_only:
        return out/"paired_summary.json"
    train_counts = outcomes["train"]["all"]["selected"]
    exclusions = []
    if train_counts["rescue"] < args.min_rescues:
        exclusions.append(f"only {train_counts['rescue']} strict rescue training layouts; require {args.min_rescues}")
    if train_counts["nominal"] < 1:
        exclusions.append("no strict successful nominal training layout")
    if not groups["validation"]:
        exclusions.append("no physically qualified validation trajectories")
    if groups["train"]:
        g = groups["train"]
        for arm in TASKS[args.task].arms:
            for phase in teacher.PHASES[args.task]:
                if not np.any((g["arm"]==ARM_INDEX[arm]) & (g["phase"]==phase)):
                    exclusions.append(f"no verified train coverage for {arm} phase {phase}")
    if exclusions:
        status = dict(status="insufficient_physical_support", reasons=exclusions, min_rescues=args.min_rescues,
                      training_selections=train_counts, outcomes_sha256=digest(out/"paired_outcomes.jsonl"))
        write_json(out/"support.json", status)
        print(json.dumps(status), flush=True)
        return out/"support.json"
    for group in groups.values():
        group["sample_weight"] = sample_weights(group,args.rescue_share)
    cv2.setNumThreads(1)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    torch.manual_seed(args.seed)
    fit = head_fit(actor,groups,args,select_device(args.device),out)
    # The learner samples the physical anchor uniformly. Keep every distinct trajectory tick and
    # use deterministic integer multiplicities so that successful corrections keep their intended mass.
    unique = groups["train"]
    repeats = anchor_repetitions(unique["sample_weight"])
    index = np.repeat(np.arange(len(repeats)), repeats)
    balanced = {k:v[index] for k,v in unique.items()}
    balanced["sample_weight"] /= repeats[index]
    balanced["source_row"] = index
    cache_meta = dict(protocol, rescue_share=args.rescue_share, branch_balance="equal layouts and arm/phase cells",
                      unique_train_rows=len(repeats), anchor_train_rows=len(index),
                      unique_rescue_rows=int(unique["rescue"].sum()), anchor_rescue_fraction=float(balanced["rescue"].mean()),
                      outcomes_sha256=digest(out/"paired_outcomes.jsonl"))
    cache = out/"metric_features.npz"
    imitation.data_arrays(cache,dict(train=balanced,validation=groups["validation"]),cache_meta)
    vision_ref = bundle.relative_to(root).as_posix() if bundle.is_relative_to(root) else str(bundle)
    if same_controller and ref_meta.get("retry_monitor_sha256")==actor_controls.get("retry_monitor_sha256"):
        copyfile(nominal_path,out/"nominal.pt")
        if digest(out/"nominal.pt") != source_hashes["nominal.pt"]:
            raise ValueError("Nominal comparison actor changed")
    else:
        policy.save_actor(out/"nominal.pt",reference,task=args.task,stage="metric_nominal",vision=vision_ref,
                          vision_sha256=meta["vision_sha256"], parent_sha256=source_hashes["nominal.pt"],
                          planner_sha256=meta["planner_sha256"],camera_stride=meta["camera_stride"],**actor_controls)
    final = out/"bc.pt"
    policy.save_actor(final,actor,task=args.task,stage="metric_physical_bc",vision=vision_ref,
                      vision_sha256=meta["vision_sha256"],parent_sha256=source_hashes["real_encoder.pt"],
                      planner_sha256=meta["planner_sha256"],camera_stride=meta["camera_stride"],**actor_controls)
    report = dict(task=args.task, action_contract=policy.FORMAT, actor_sha256=digest(final), **actor_controls,
                  protocol_sha256=digest(out/"protocol.json"), parent_sha256=source_hashes["real_encoder.pt"],
                  nominal_sha256=digest(out/"nominal.pt"), cache_sha256=digest(cache),
                  outcomes_sha256=cache_meta["outcomes_sha256"], source_hashes=source_hashes,
                  teacher_sha256=teacher_sha, src=source.as_posix(),
                  joints=list(JOINT_NAMES), physical=fit, min_train_rescues=args.min_rescues,
                  lr=args.lr, batch_size=args.batch_size, epochs=args.epochs, seed=args.seed,
                  requested_rescue_share=args.rescue_share, sac_anchor_rescue_share=cache_meta["anchor_rescue_fraction"])
    write_json(out/"fit.json",report)
    write_json(out/"support.json",dict(status="fitted", training_selections=train_counts, actor_sha256=report["actor_sha256"]))
    return final


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    stage_control.cli(p)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--task",choices=tuple(teacher.PHASES),required=True)
    p.add_argument("--source",type=Path,required=True,help="Original metric imitation directory")
    p.add_argument("--bundle",type=Path,help="Relocated copy of the original sensor bundle")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--device",choices=("cpu","cuda","auto"),default="auto")
    p.add_argument("--collector-device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--collect-only",action="store_true")
    p.add_argument("--rerun-expert",action="store_true",help="Replay both branches, ignoring original expert scene caches")
    for split in SPLITS:
        p.add_argument("--"+split+"-count",type=int,help="Use the first N seeds of the source split")
        p.add_argument("--extra-"+split,nargs=2,action="append",type=int,metavar=("FIRST","COUNT"),default=[])
    p.add_argument("--min-rescues",type=int,default=3,help="Minimum independent full-course training rescues for fitting")
    p.add_argument("--rescue-share",type=float,default=.5)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--seed",type=int,default=419)
    print(run(p.parse_args(argv)),flush=True)


if __name__ == "__main__":
    main()
