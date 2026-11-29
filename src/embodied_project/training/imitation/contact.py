"""Fit metric contact control from real motion pretraining and verified execution in simulation."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import deepcopy
import gc
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.conventions import ARM_INDEX, ARM_NAMES, JOINT_NAMES, DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.data.adapters import JointCalibration
from embodied_project.data.eai import EaiDataset, split_episodes
from embodied_project.artifacts import digest
from embodied_project.policy.contract import rgb_views
from embodied_project.data.control_frames import control_frames
from embodied_project.policy.recurrent import select_device
from embodied_project.data.contact_segments import contact_segments, data_fingerprint
from embodied_project.training.imitation.features import pack, source_location
from embodied_project.policy.local.network import ACTION_LIMITS as AUX_LIMITS
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT, write_json
import embodied_project.controllers.stage_feedback as stage_control
import embodied_project.policy.contact.policy as policy
import embodied_project.training.imitation.expert as teacher
from embodied_project.perception.wrist.sensor import CONTROL_FORMAT, MetricSensor


def atomic_npz(path, arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def real_controls(data, episode, calibration):
    times, states, commands = data.read_joints(episode)
    indices = control_frames(times, len(commands))
    # The wrist predictor consumes calibrated absolute joint angles. The auxiliary action is a
    # same-encoder difference, for which the real hardware zero cancels exactly.
    scale, offset = np.asarray(calibration.scale), np.asarray(calibration.offset)
    q = ((states[indices]-offset)/scale).astype(np.float32)
    u = ((commands[indices]-offset)/scale).astype(np.float32)
    return indices, q, u


def real_episode(data, episode, calibration, sensor, stride):
    indices, q, u = real_controls(data, episode, calibration)
    task = data.layout.task
    rows = []
    for ai, arm in enumerate(data.layout.arms):
        joints = slice(6*ai, 6*ai+6)
        sections = contact_segments(u[:, joints][:, 5], task)
        clips = {p: range(sections[p][0]+1, sections[p][1]+1) for p in teacher.PHASES[task] if p in sections}
        wanted = sorted({i for clip in clips.values() for i in clip[::stride]})
        if not wanted:
            continue
        cameras = ("front", arm+"_wrist")
        with closing(data.synchronized_frames_at(episode, cameras, indices[wanted])) as images:
            frames = [rgb_views(cameras, frame).transpose(0, 2, 3, 1) for _, frame in images]
        if len(frames) != len(wanted):
            raise ValueError(f"Incomplete synchronized RGB for {task} trajectory {episode}")
        geometry = {}
        for begin in range(0, len(frames), 24):
            batch = np.stack(frames[begin:begin+24])
            ticks = wanted[begin:begin+len(batch)]
            outputs = sensor.measure_batch(batch[:, 0], batch[:, 1], q[ticks, joints], arm)
            for j, t in enumerate(ticks):
                geometry[t] = {name: (xy[j], relative[j], prob[j]) for name, (xy, relative, prob) in outputs.items()}
        for phase, clip in clips.items():
            if not clip:
                continue
            history = deque(maxlen=policy.HISTORY)
            entry = q[clip[0], joints]
            for tick, i in enumerate(clip):
                sensed = geometry[clip[tick//stride*stride]]
                history.append(policy.frame(sensed, q[i, joints], None, None, entry, task, arm, phase, tick))
                raw = u[i, joints]-q[i, joints]
                rows.append((policy.window(history), np.clip(raw/AUX_LIMITS, -1., 1.), raw,
                             episode, ARM_INDEX[arm], phase))
    return rows


def data_arrays(path, groups, meta):
    payload = dict(metadata=json.dumps(meta), action_contract=meta["action_contract"], task=meta["task"],
                   vision_sha256=meta["vision_sha256"], camera_stride=meta["camera_stride"])
    if meta["action_contract"] == policy.FORMAT:
        payload["feedback"] = json.dumps(meta.get("feedback", {}), sort_keys=True)
        if meta.get("retry_monitor_sha256"):
            payload["retry_monitor_sha256"]=meta["retry_monitor_sha256"]
    for split, group in groups.items():
        for key, values in group.items():
            name = {("train", "obs"): "windows", ("train", "actions"): "actions",
                    ("validation", "obs"): "val_windows", ("validation", "actions"): "val_actions"}.get((split, key))
            payload[name or f"{split}_{key}"] = values
    atomic_npz(path, payload)


def read_arrays(path, expected, physical):
    with np.load(path, allow_pickle=False) as src:
        metadata = json.loads(str(src["metadata"].item()))
        if physical:
            metadata["feedback"] = stage_control.settings(metadata["task"], metadata.get("feedback"))
            observed_pin=stage_control.recorded_retry_fingerprint(metadata)
            if observed_pin is not None:
                metadata["retry_monitor_sha256"]=observed_pin
            if "feedback" in src and json.loads(str(src["feedback"].item())) != metadata["feedback"]:
                raise ValueError(f"Physical cache feedback fields disagree in {path}")
            if "retry_monitor_sha256" in src and str(src["retry_monitor_sha256"].item())!=metadata.get("retry_monitor_sha256"):
                raise ValueError(f"Physical cache retry-monitor fields disagree in {path}")
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Incompatible source metadata in {path}")
        result = {}
        for split, xname, yname in (("train", "windows", "actions"), ("validation", "val_windows", "val_actions")):
            extra = ("seed", "arm", "phase", "raw_delta_rad") + (("nominal_rad", "issued_rad", "measured_rad") if physical else ())
            group = {k: src[f"{split}_{k}"] for k in extra}
            group.update(obs=src[xname], actions=src[yname])
            n = len(group["seed"])
            if (not n or any(len(v) != n for v in group.values()) or group["obs"].shape != (n, 4, 48)
                    or group["actions"].shape != (n, 6) or not all(np.isfinite(v).all() for v in group.values())
                    or np.any(np.abs(group["actions"])>1.00001)):
                raise ValueError(f"Invalid samples in {path} ({split})")
            if physical:
                np.testing.assert_allclose(policy.decode_action(group["nominal_rad"], group["actions"]),
                                           group["issued_rad"], atol=2e-6, rtol=0)
            elif "episodes" in metadata:
                assigned = set(metadata["episodes"][split])
                sampled = set(metadata.get("sampled_episodes", metadata["episodes"])[split])
                if not set(group["seed"]) <= sampled <= assigned:
                    raise ValueError(f"Real samples fall outside their declared {split} trajectories in {path}")
                np.testing.assert_allclose(group["actions"], np.clip(group["raw_delta_rad"]/AUX_LIMITS, -1., 1.),
                                           atol=2e-6, rtol=0)
            result[split] = group
    if set(result["train"]["seed"]) & set(result["validation"]["seed"]):
        raise ValueError(f"A trajectory appears in both splits of {path}")
    return result, metadata


def real_source(root, task, seed, stride, vision_sha256, *, dataset=None, calibration=None):
    dataset, data_ref = source_location(root, dataset or f"datasets/eai/{task}")
    calibration_name = "sort" if task == "sort" else "lift"
    calibration, cal_ref = source_location(root, calibration or f"configs/calibration/{calibration_name}-sim-nominal.json")
    data = EaiDataset(dataset, task=task)
    split_ids = {s: list(v) for s, v in split_episodes(data.episodes, seed).items()}
    meta = dict(task=task, action_contract="eai_auxiliary_measured_delta_v1", vision_sha256=vision_sha256,
                camera_stride=stride, episodes=split_ids, dataset=data_ref, dataset_sha256=data_fingerprint(dataset),
                calibration=cal_ref, calibration_sha256=digest(calibration), action_limits_rad=AUX_LIMITS.tolist(),
                selection="whole trajectories; test trajectories excluded", action="recorded issued - measured, in rad",
                transfer="fusion + recurrent encoder only", nominal_and_waypoint="unobserved; masked", policy_schema=policy._schema())
    return data, JointCalibration.from_file(calibration, TASKS[task]), meta


def write_real_features(path, data, converter, sensor, meta, *, sampled=None):
    split_ids = meta["episodes"] if sampled is None else sampled
    if sampled is not None:
        for split in ("train", "validation"):
            if len(set(sampled[split])) != len(sampled[split]) or not set(sampled[split]) <= set(meta["episodes"][split]):
                raise ValueError(f"Unexpected trajectory in the requested {split} sample")
        meta = dict(meta, sampled_episodes=sampled)
    groups = {}
    for split in ("train", "validation"):
        rows = []
        for j, episode in enumerate(split_ids[split], 1):
            rows.extend(real_episode(data, episode, converter, sensor, meta["camera_stride"]))
            if j%20 == 0 or j == len(split_ids[split]):
                print(json.dumps(dict(source="eai", split=split, trajectories=j, ticks=len(rows))), flush=True)
        groups[split] = pack(rows)
    data_arrays(path, groups, meta)
    return groups, meta


def real_data(root, out, args, options, device):
    data, converter, meta = real_source(root, args.task, args.seed, args.camera_stride, options["vision_sha256"],
                                       dataset=args.dataset, calibration=args.calibration)
    path = root/args.real_features if args.real_features else out/"real_features.npz"
    if path.exists():
        return read_arrays(path, meta, physical=False)
    if args.real_features:
        raise FileNotFoundError(path)
    sensor = MetricSensor(root, options["vision"], device=str(device))
    return write_real_features(path, data, converter, sensor, meta)


_worker_policy = None


def init_worker(root, task, bundle, device, stride, feedback=None, retry_monitor_sha256=None):
    global _worker_policy
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    controls=stage_control.control_fields(task,{},feedback,retry_monitor_sha256=retry_monitor_sha256)
    _worker_policy = policy.build_policy(root, task, policy.LocalActor(), bundle, device, stride, **controls)


def collect_one(job):
    split, seed, path, signature, noise, stop = job
    info, rows = teacher.demonstrated_episode(_worker_policy, seed, noise, stop.is_file)
    # The episode-local teacher registers a bound callback and keeps its SAPIEN scene
    # alive until cyclic collection. Release its Vulkan buffers before the next layout.
    gc.collect()
    arrays = pack(rows, physical=True) if rows else {}
    arrays.update(info=json.dumps(info), signature=signature, split=split, layout=np.int64(seed))
    atomic_npz(path, arrays)
    return split, seed, info["success"], len(rows)


def feedback_contract(task, requested, retry_monitor_sha256=None, *, source=None):
    result=stage_control.control_fields(task,source or {},requested,retry_monitor_sha256=retry_monitor_sha256)
    if result["feedback"].get("verify_grasp") or (task == "stack" and result["feedback"].get("guarded_stages")):
        result["retry_qualification"] = "only_last_physically_started_pick_attempt_v1"
    if result["feedback"].get("verify_sort_grasp"):
        result["retry_qualification"] = "latest_physically_started_pick_per_arm_v1"
    return result


def collection_meta(root, args, options):
    train = list(range(args.train_seed, args.train_seed+args.train_layouts))
    val = list(range(args.validation_seed, args.validation_seed+args.validation_layouts))
    if set(train)&set(val):
        raise ValueError("Physical training and validation layout seeds must be disjoint")
    return dict(task=args.task, action_contract=policy.FORMAT, vision_sha256=options["vision_sha256"],
                planner_sha256=options["planner_sha256"], camera_stride=args.camera_stride,
                action_limits_rad=policy.LOCAL_LIMITS.tolist(), training_seeds=train, validation_seeds=val,
                noise_std_rad=args.noise, teacher=teacher.METHOD, teacher_sha256=digest(teacher.__file__),
                sensor_inputs="metric RGB outputs and measured joints before the current command",
                qualification="two pads >=5cm for three consecutive post-command frames ending at handoff, plus pre-command certification; full success for Lift and all placement labels",
                phases=list(teacher.PHASES[args.task]),
                **feedback_contract(args.task, options.get("feedback"),options.get("retry_monitor_sha256")))


def collect_physical(root, out, args, options, device):
    meta = collection_meta(root, args, options)
    signature = json.dumps({k: v for k, v in meta.items() if k not in ("training_seeds", "validation_seeds")}, sort_keys=True)
    receipt = out/"protocol.json"
    if receipt.is_file():
        previous = json.loads(receipt.read_bytes())
        previous.setdefault("feedback", {})
        if any(previous.get(k) != v for k, v in meta.items() if k not in ("training_seeds", "validation_seeds")):
            raise ValueError("Existing physical output uses a different collection protocol")
    write_json(receipt, meta)
    all_jobs = []
    for split, seeds in (("train", meta["training_seeds"]), ("validation", meta["validation_seeds"])):
        directory = out/"teacher"/split
        directory.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            path = directory/f"scene-{seed}.npz"
            other = "validation" if split == "train" else "train"
            if (out/"teacher"/other/path.name).exists():
                raise ValueError(f"Layout {seed} has already been collected for the other split")
            all_jobs.append((split, seed, path, signature, args.noise, out/"stop.request"))
    missing = [job for job in all_jobs if not job[2].is_file()]
    setup = (root, args.task, options["vision"], str(device), args.camera_stride, meta["feedback"],meta.get("retry_monitor_sha256"))
    if missing:
        pool = None
        try:
            if args.workers > 1:
                pool = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=init_worker, initargs=setup)
                outcomes = pool.map(collect_one, missing)
            else:
                init_worker(*setup)
                outcomes = map(collect_one, missing)
            for i, (split, seed, success, n) in enumerate(outcomes, 1):
                print(json.dumps(dict(source="physical_teacher", split=split, seed=seed, success=success,
                                      qualified_ticks=n, newly_written=i, remaining=len(missing)-i)), flush=True)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
    groups = {"train": defaultdict(list), "validation": defaultdict(list)}
    stats = {s: dict(attempted=0, successes=0, qualified=0, ticks=0) for s in groups}
    with (out/"teacher_episodes.jsonl").open("w", encoding="utf-8") as log:
        for split, seed, path, *_ in all_jobs:
            with np.load(path, allow_pickle=False) as src:
                if (str(src["signature"].item()) != signature or str(src["split"].item()) != split or int(src["layout"].item()) != seed):
                    raise ValueError(f"Teacher scene provenance mismatch at {path}")
                info = json.loads(str(src["info"].item()))
                print(json.dumps(dict(split=split, **info)), file=log)
                n = info["qualified_ticks"]
                summary = stats[split]
                summary["attempted"] += 1
                summary["successes"] += int(info["success"])
                summary["qualified"] += int(n > 0)
                summary["ticks"] += n
                if n:
                    if np.any(src["seed"] != seed) or len(src["seed"]) != n:
                        raise ValueError(f"Mismatched teacher rows in {path}")
                    for name in ("obs", "actions", "raw_delta_rad", "seed", "arm", "phase", "nominal_rad", "issued_rad", "measured_rad"):
                        groups[split][name].append(src[name])
    write_json(out/"teacher_summary.json", stats)
    for split, part in groups.items():
        if not part:
            raise ValueError(f"No physically qualified {split} examples. See teacher_summary.json and per-scene outcomes")
        groups[split] = {name: np.concatenate(pieces) for name, pieces in part.items()}
    path = out/"metric_features.npz"
    data_arrays(path, groups, meta)
    return groups, meta


def balanced_weights(group):
    keys = list(zip(group["arm"].tolist(), group["phase"].tolist(), group["seed"].tolist(), strict=True))
    counts = Counter(keys)
    layouts = Counter((arm, phase) for arm, phase, seed in counts)
    weights = np.asarray([1./(counts[key]*layouts[key[:2]]) for key in keys], dtype=np.float64)
    return weights/weights.sum()


def fit(actor, groups, limits, args, device, stage, out, epochs):
    x, y = (torch.as_tensor(groups["train"][k], device=device) for k in ("obs", "actions"))
    valid, target = (torch.as_tensor(groups["validation"][k], device=device) for k in ("obs", "actions"))
    weights = balanced_weights(groups["train"])
    vw = torch.as_tensor(balanced_weights(groups["validation"]), device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    best = float("inf")
    started = monotonic()
    with (out/(stage+"_metrics.jsonl")).open("w", encoding="utf-8") as log:
        for epoch in range(epochs+1):
            if epoch:
                actor.train()
                ids = rng.choice(len(x), len(x), replace=True, p=weights)
                for start in range(0, len(ids), args.batch_size):
                    index = torch.as_tensor(ids[start:start+args.batch_size], device=device)
                    loss = F.smooth_l1_loss(actor(x[index]), y[index], beta=.1)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 2., error_if_nonfinite=True)
                    opt.step()
            actor.eval()
            with torch.inference_mode():
                pred = torch.cat([actor(batch) for batch in valid.split(512)])
                score = float(((pred-target).abs().mean(1)*vw).sum())
            if not np.isfinite(score):
                raise ValueError("Nonfinite BC validation loss")
            if score < best:
                best, best_epoch, best_state = score, epoch, deepcopy(actor.state_dict())
            record = dict(epoch=epoch, balanced_validation_mae=score)
            print(json.dumps(record), file=log, flush=True)
            if epoch%5 == 0 or epoch == epochs:
                print(json.dumps(dict(stage=stage, **record)), flush=True)
    actor.load_state_dict(best_state)
    actor.eval()
    reports = {}
    with torch.inference_mode():
        for split, g in groups.items():
            predictions = torch.cat([actor(batch) for batch in torch.as_tensor(g["obs"], device=device).split(512)]).cpu().numpy()
            if "issued_rad" in g:
                actual = g["issued_rad"]-g["nominal_rad"]
                diff = policy.decode_action(g["nominal_rad"], predictions)-g["issued_rad"]
            else:
                actual = g["actions"]*limits
                diff = predictions*limits-actual
            parts = {}
            for arm, phase in sorted(set(zip(g["arm"].tolist(), g["phase"].tolist(), strict=True))):
                mask = (g["arm"]==arm) & (g["phase"]==phase)
                error, baseline = np.abs(diff[mask]), np.abs(actual[mask])
                parts[f"{ARM_NAMES[arm]}:{phase}"] = dict(ticks=int(mask.sum()), layouts=len(np.unique(g["seed"][mask])),
                    mae_rad=float(error.mean()), zero_mae_rad=float(baseline.mean()),
                    mae_by_joint_rad=dict(zip(JOINT_NAMES, error.mean(0).tolist(), strict=True)),
                    zero_by_joint_rad=dict(zip(JOINT_NAMES, baseline.mean(0).tolist(), strict=True)),
                    jaw_nonzero_ticks=int((baseline[:,5]>1e-5).sum()),
                    jaw_label_quantiles_rad=np.quantile(actual[mask,5], [0,.25,.5,.75,1]).tolist(),
                    label_bounds_exceeded_fraction=(np.abs(g["raw_delta_rad"][mask])>limits+1e-6).mean(0).tolist())
            reports[split] = parts
    return dict(best_epoch=best_epoch, balanced_validation_mae=best, by_arm_phase=reports,
                weighting="equal arm/phase, equal physical layout or real trajectory within each group",
                seconds=monotonic()-started)


def require_coverage(groups, task):
    for split, data in groups.items():
        for arm in TASKS[task].arms:
            for phase in teacher.PHASES[task]:
                take = (data["arm"] == ARM_INDEX[arm]) & (data["phase"] == phase)
                if not take.any():
                    raise ValueError(f"No qualified {split} {arm} phase {phase} examples. Extend physical collection")
                if split == "train" and phase in (2, 6) and not np.any(np.abs(data["actions"][take, 5]) > 1e-5):
                    raise ValueError(f"No executed nonzero jaw supervision for {arm} phase {phase}")


def run(args):
    if (min(args.workers, args.camera_stride, args.train_layouts, args.validation_layouts, args.batch_size,
            args.epochs, args.aux_epochs) < 1 or min(args.train_seed, args.validation_seed, args.seed) < 0
            or args.lr <= 0 or not np.isfinite(args.lr) or args.noise < 0 or not np.isfinite(args.noise)):
        raise ValueError("Invalid fitting schedule, seeds, or actuator noise")
    root = args.root.resolve()
    out = root/args.output
    out.mkdir(parents=True, exist_ok=True)
    bundle, reference = source_location(root, args.bundle)
    record = json.loads(bundle.read_text(encoding="utf-8"))
    if record.get("task") != args.task:
        raise ValueError("Vision bundle task does not match the requested task")
    options = dict(task=args.task, vision=reference, vision_sha256=digest(bundle),
                   planner_sha256=digest(root/f"configs/policies/{args.task}.json"), camera_stride=args.camera_stride)
    requested = getattr(args, "feedback", None)
    cache_meta = None
    if args.mode != "real" and (args.physical_features is not None or args.mode == "fit"):
        cache = root/args.physical_features if args.physical_features else out/"metric_features.npz"
        with np.load(cache, allow_pickle=False) as src:
            cache_meta = json.loads(str(src["metadata"].item()))
    physical_feedback = feedback_contract(args.task, requested,getattr(args,"retry_monitor_sha256",None),source=cache_meta)
    actor_controls={k:v for k,v in physical_feedback.items() if k!="retry_qualification"}
    options.update(actor_controls)
    if cache_meta is not None:
        cache_meta["feedback"] = stage_control.settings(cache_meta["task"], cache_meta.get("feedback"))
        observed_pin=stage_control.recorded_retry_fingerprint(cache_meta)
        if observed_pin is not None:
            cache_meta["retry_monitor_sha256"]=observed_pin
        if any(cache_meta.get(k) != value for k, value in physical_feedback.items()):
            raise ValueError("Requested feedback differs from the physical cache collecting policy")
    device = select_device(args.device)
    cv2.setNumThreads(1)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(args.seed)
    total = monotonic()
    nominal = out/"nominal.pt"
    if args.mode != "collect":
        if nominal.exists():
            existing, saved = policy.load_actor(nominal, task=args.task, vision_sha256=options["vision_sha256"])
            if (saved["stage"] != "metric_nominal" or saved["planner_sha256"] != options["planner_sha256"]
                    or not stage_control.same_recorded_controls(options,saved)
                    or saved["camera_stride"] != args.camera_stride or any(torch.count_nonzero(p) for p in existing.mean.parameters())):
                raise ValueError("An incompatible nominal actor already exists in the output directory")
        else:
            policy.save_actor(nominal, policy.LocalActor(), stage="metric_nominal", **options)
    if args.mode in ("full", "real"):
        if args.prior is not None:
            raise ValueError("Use --mode fit to supply an existing real encoder")
        prior = out/"real_encoder.pt"
        receipt = out/"real_prior.json"
        started = monotonic()
        real, rm = real_data(root, out, args, options, device)
        extraction_seconds = monotonic()-started
        draft = policy.LocalActor().to(device)
        rfit = fit(draft, real, AUX_LIMITS, args, device, "real_auxiliary", out, args.aux_epochs)
        encoder = policy.LocalActor().to(device)
        encoder.fusion.load_state_dict(draft.fusion.state_dict())
        encoder.memory.load_state_dict(draft.memory.state_dict())
        policy.save_actor(prior, encoder, stage="eai_metric_encoder_zero_residual", parent_sha256=digest(nominal), **options)
        features = root/args.real_features if args.real_features else out/"real_features.npz"
        write_json(receipt, dict(data=rm, fit=rfit, checkpoint_sha256=digest(prior), cache_sha256=digest(features),
                                 feature_seconds=extraction_seconds, head_discarded=True, **actor_controls))
        del real, draft, encoder
        if args.mode == "real":
            return prior
    if args.mode in ("full", "collect") and args.physical_features is None:
        started = monotonic()
        collector_device = getattr(args, "collector_device", None) or device
        physical, meta = collect_physical(root, out, args, options, collector_device)
        path = out/"metric_features.npz"
        collection_seconds = monotonic()-started
    else:
        path = root/args.physical_features if args.physical_features else out/"metric_features.npz"
        expected = dict(task=args.task, action_contract=policy.FORMAT, camera_stride=args.camera_stride,
                        vision_sha256=options["vision_sha256"], planner_sha256=options["planner_sha256"],
                        action_limits_rad=policy.LOCAL_LIMITS.tolist(), teacher=teacher.METHOD, **physical_feedback)
        if record.get("format") != CONTROL_FORMAT and cache_meta.get("teacher") == teacher.LEGACY_METHOD:
            expected["teacher"] = teacher.LEGACY_METHOD
        physical, meta = read_arrays(path, expected, physical=True)
        write_json(out/"protocol.json", meta)
        collection_seconds = None
    if set(meta["training_seeds"]) & set(meta["validation_seeds"]):
        raise ValueError("Shared scene in attempted physical train and validation seed ranges")
    for split, allowed in (("train", meta["training_seeds"]), ("validation", meta["validation_seeds"])):
        if not set(physical[split]["seed"]).issubset(allowed):
            raise ValueError("A qualified physical sample lies outside the declared layout split")
    require_coverage(physical, args.task)
    if args.mode == "collect":
        return path
    prior = root/args.prior if args.prior else out/"real_encoder.pt"
    actor, parent_meta = policy.load_actor(prior, task=args.task, device=device, vision_sha256=options["vision_sha256"])
    if (parent_meta["stage"] != "eai_metric_encoder_zero_residual" or parent_meta["camera_stride"] != args.camera_stride
            or parent_meta["planner_sha256"] != options["planner_sha256"]):
        raise ValueError("Physical BC requires the matching real-trajectory encoder")
    pfit = fit(actor, physical, policy.LOCAL_LIMITS, args, device, "physical", out, args.epochs)
    final = out/"bc.pt"
    policy.save_actor(final, actor, stage="metric_physical_bc", parent_sha256=digest(prior), **options)
    write_json(out/"fit.json", dict(task=args.task, action_contract=policy.FORMAT, physical=pfit, **actor_controls,
               parent_sha256=digest(prior), actor_sha256=digest(final), cache_sha256=digest(path),
               protocol_sha256=digest(out/"protocol.json"), nominal_sha256=digest(nominal),
               collection_seconds=collection_seconds, total_invocation_seconds=monotonic()-total))
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage_control.cli(parser)
    parser.add_argument("--mode", choices=("full", "real", "collect", "fit"), default="full")
    parser.add_argument("--task", choices=tuple(teacher.PHASES), required=True)
    parser.add_argument("--bundle", "--vision", dest="bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--real-features", type=Path, help="Use a compatible real-exposure cache")
    parser.add_argument("--physical-features", type=Path, help="Use a qualified simulation cache")
    parser.add_argument("--prior", type=Path, help="A real_encoder.pt from the same bundle, for --mode fit")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--collector-device", choices=("cpu", "cuda"),
                        help="Device for each simulation worker's frozen sensors. Defaults to the fitting device.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--camera-stride", type=int, default=2)
    parser.add_argument("--train-layouts", type=int, default=96)
    parser.add_argument("--validation-layouts", type=int, default=32)
    parser.add_argument("--train-seed", type=int, default=3_612_000)
    parser.add_argument("--validation-seed", type=int, default=9_612_000)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--aux-epochs", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--noise", type=float, default=DEFAULT_ACTION_NOISE_STD_RAD)
    print(run(parser.parse_args()), flush=True)


if __name__ == "__main__":
    main()
