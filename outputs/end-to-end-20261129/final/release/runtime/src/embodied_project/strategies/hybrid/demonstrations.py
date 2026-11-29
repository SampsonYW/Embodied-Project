"""Fit the deployed movement coefficients to recorded local joint targets."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from embodied_project.conventions import JOINT_NAMES
from embodied_project.data.adapters import JointCalibration
from embodied_project.data.eai import EaiDataset, split_episodes
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import rgb_views
from embodied_project.strategies.control.demonstrations import control_frames
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.structured.vision import load_detector
from embodied_project.tasks import TASKS
from embodied_project.workspace import write_json
from .movement import PHASES, PHASE_NAMES, SHAPE, correction, features, model_data, sources_for
from .policy import LIMITS_RAD


def _dataset_hashes(dataset_dir):
    root = Path(dataset_dir)
    manifest = sha256()
    info_hash = None
    for group in ("data", "meta", "videos"):
        files = sorted(p.relative_to(root).as_posix() for p in (root / group).rglob("*") if p.is_file())
        if not files:
            raise ValueError(f"Missing {group} source files in {root}")
        for name in files:
            fingerprint = digest(root / name)
            manifest.update(f"{fingerprint}  {name}\n".encode("utf-8"))
            if name == "meta/info.json":
                info_hash = fingerprint
    if info_hash is None:
        raise ValueError(f"Missing meta/info.json in {root}")
    return manifest.hexdigest(), info_hash


def data_fingerprint(dataset_dir):
    """SHA-256 of sorted sha256sum records with dataset-relative POSIX paths."""
    return _dataset_hashes(dataset_dir)[0]


def contact_segments(gripper, task):
    """Label the first sustained open-close cycle and its subsequent release, in control ticks."""
    signal = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(gripper, 1, mode="edge"), 3), axis=1)
    low, high = np.quantile(signal, [.1, .9])
    if high - low < .1:  # radians of travel, unaffected by the encoder zero
        return {}
    opened = signal >= low + .72*(high-low)
    closed = signal <= low + .28*(high-low)

    def sustained(mask, begin):
        hits = np.flatnonzero(mask[begin:-2] & mask[begin+1:-1] & mask[begin+2:])
        return begin + int(hits[0]) if len(hits) else None

    first_open = sustained(opened, 0)
    if first_open is None:
        return {}
    close_end = sustained(closed, first_open + 1)
    if close_end is None:
        return {}
    close_start = int(np.flatnonzero(opened[:close_end])[-1])
    segments = {1: (max(first_open, close_start-25), close_start), 2: (close_start, close_end)}
    release_end = sustained(opened, close_end+1) if task != "lift" else None
    if release_end is not None:
        release_start = int(np.flatnonzero(closed[:release_end])[-1])
        middle = (close_end + release_start) // 2
        segments[3] = (close_end, min(close_end+26, middle))
        segments[5] = (max(middle, release_start-26), release_start)
        segments[6] = (release_start, release_end)
    else:
        segments[3] = (close_end, min(len(signal)-1, close_end+26))
    return {i: (a,b) for i,(a,b) in segments.items() if b > a}


def episode_samples(dataset, ident, calibration, detector, stride):
    times, measured, commanded = dataset.read_joints(ident)
    indices = control_frames(times, len(commanded))
    # All downstream target/observation terms are differences within this arm/episode.
    # Converting scale alone makes these differences invariant to any assumed hardware zero.
    scale = np.asarray(calibration.scale)
    q, u = measured[indices] / scale, commanded[indices] / scale
    task = dataset.layout.task
    ramp = .78 if task == "stack" else .76
    samples = []
    for arm_id, arm in enumerate(dataset.layout.arms):
        sl = slice(6*arm_id, 6*arm_id + 6)
        state, action = q[:, sl], u[:, sl]
        sections = contact_segments(action[:, -1], task)
        observations = sorted({a+1+tick for a,b in sections.values() for tick in range(0,b-a,stride)})
        if not observations:
            continue
        cameras = (arm + "_wrist",)
        raw = indices[observations]
        with_frames = dataset.synchronized_frames_at(ident, cameras, raw)
        try:
            pixels = [rgb_views(cameras, images)[0] for _,images in with_frames]
        finally:
            with_frames.close()
        if len(pixels) != len(raw):
            raise ValueError(f"Incomplete {arm} wrist observations for demonstration {ident}")
        views = dict(zip(observations, detector.measure(np.stack(pixels)), strict=True))
        for phase,(a,b) in sections.items():
            start = action[a] if task == "stack" else state[a]
            travel = action[b]-start
            for tick in range(b-a):
                i = a+1+tick
                progress = (tick+1)/(b-a)
                nominal = start + min(1., progress/ramp)*travel
                x = features(progress, travel, nominal-state[i], views[a+1+tick//stride*stride], arm, task)
                samples.append((phase, x, action[i]-nominal, 1./(b-a), action[i]-state[i]))
    return samples


def regression(samples, ridge, *, prior=None):
    if ridge <= 0:
        raise ValueError("Ridge penalty must be positive")
    weights = np.zeros(SHAPE, np.float32) if prior is None else np.array(prior,dtype=np.float32,copy=True)
    for i,phase in enumerate(PHASES):
        rows = [r for r in samples if r[0] == phase]
        if not rows:
            continue
        x = np.stack([r[1] for r in rows]).astype(np.float64)
        y = np.clip(np.stack([r[2] for r in rows]) / LIMITS_RAD, -1., 1.)
        importance = np.array([r[3] for r in rows])
        for joint in range(6):
            design = x[:,joint]
            xt = design.T * importance
            weights[i,joint] = np.linalg.solve(xt @ design + ridge*np.eye(design.shape[1]),
                                               xt @ y[:,joint] + ridge*weights[i,joint])
    return weights


def score(samples, weights):
    report = {}
    for i,phase in enumerate(PHASES):
        rows = [r for r in samples if r[0] == phase]
        if not rows:
            continue
        target = np.stack([r[2] for r in rows])
        importance = np.array([r[3] for r in rows])
        hold_error = np.stack([r[4] for r in rows])
        estimate = correction(weights[i], np.stack([r[1] for r in rows]))
        errors = dict(demo_waypoint_interpolation_mae_rad=np.abs(target),
                      hold_position_mae_rad=np.abs(hold_error),
                      imitation_mae_rad=np.abs(estimate - target),
                      target_outside_residual_bounds_fraction=np.abs(target) > LIMITS_RAD,
                      residual_clipping_floor_mae_rad=np.maximum(np.abs(target) - LIMITS_RAD, 0.))
        per_joint = {name: np.average(error, axis=0, weights=importance) for name, error in errors.items()}
        report[PHASE_NAMES[i]] = dict(samples=len(rows), **{name: float(v.mean()) for name, v in per_joint.items()},
            by_joint={joint: {name: float(v[j]) for name, v in per_joint.items()}
                      for j, joint in enumerate(JOINT_NAMES)})
    return report


def fit_demonstrations(root, task, dataset_path, calibration_path, vision, directory, *, seed, device, stride,
                       ridge=.5, max_train=0, max_validation=0):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    data = EaiDataset(root / dataset_path, task=task)
    calibration = JointCalibration.from_file(root / calibration_path, TASKS[task])
    detector = load_detector(root / vision, select_device(device))
    split = split_episodes(data.episodes, seed)
    ids = {part: list(split[part])[:limit or None] for part,limit in
           (("train",max_train), ("validation",max_validation))}
    sources = sources_for(root, task, vision)
    samples, used = {}, {}
    for part, episodes in ids.items():
        samples[part], used[part] = [], []
        for ident in episodes:
            rows = episode_samples(data, ident, calibration, detector, stride)
            if rows:
                used[part].append(ident)
                samples[part].extend(rows)
        required = set(PHASES[:3] if task=="lift" else PHASES)
        if not required.issubset({r[0] for r in samples[part]}):
            raise ValueError(f"Incomplete contact-phase coverage in {task} {part}")
    weights = regression(samples["train"], ridge)
    path = directory / "imitation.json"
    model = model_data(task,sources,weights,stride,"imitation")
    data_hash, info_hash = _dataset_hashes(data.root)
    model["demonstrations"] = dict(dataset=str(dataset_path), calibration_sha256=digest(root/calibration_path),
                                   dataset_info_sha256=info_hash, dataset_sha256=data_hash)
    write_json(path, model)
    write_json(directory/"fit.json", dict(splits=split, sampled=ids, used=used, ridge=ridge,
        labels="issued demo joint target minus interpolated demo phase waypoint command, radians",
        baselines=dict(demo_waypoint_interpolation="ramped interpolation from the demo phase start to its recorded future endpoint",
                       hold_position="measured joint position at the same recorded observation and action index"),
        residual_limits_rad=dict(zip(JOINT_NAMES, LIMITS_RAD.tolist(), strict=True)),
        validation=score(samples["validation"],weights), training=score(samples["train"],weights),
        model_sha256=digest(path)))
    return path
