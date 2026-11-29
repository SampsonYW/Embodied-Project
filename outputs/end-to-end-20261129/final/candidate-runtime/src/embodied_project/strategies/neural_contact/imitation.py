"""Fit the neural contact actor on causally packed, episode-split demonstrations."""
import argparse
from collections import deque
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.conventions import JOINT_NAMES
from embodied_project.data.adapters import JointCalibration
from embodied_project.data.eai import EaiDataset, split_episodes
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import rgb_views
from embodied_project.strategies.control.demonstrations import control_frames
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.hybrid.demonstrations import contact_segments, data_fingerprint
from embodied_project.strategies.structured.vision import load_detector
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT, write_json
from .model import ACTION_LIMITS, FRAME_SIZE, HISTORY, ContactActor, encode_action, frame, load_actor, save_actor, window


FIELDS = ("obs", "actions", "delta_rad", "episode", "skill", "arm", "tick")
SKILLS = ("pick", "place")


def skill_runs(gripper, task):
    sections = contact_segments(gripper, task)
    for skill, phases in (("pick", (1, 2, 3)), ("place", (5, 6))):
        indices = sorted({i for p in phases if p in sections for i in range(sections[p][0], sections[p][1]+1)})
        if indices:
            for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
                yield skill, run


def episode_rows(data, episode, calibration, detector, stride):
    times, measured, issued = data.read_joints(episode)
    indices = control_frames(times, len(issued))
    q = np.asarray(measured[indices] / calibration.scale, dtype=np.float32)
    u = np.asarray(issued[indices] / calibration.scale, dtype=np.float32)
    task, arms = data.layout.task, data.layout.arms
    runs = [(i, arm, skill, steps) for i, arm in enumerate(arms)
            for skill, steps in skill_runs(u[:,6*i+5], task)]
    reads = sorted({int(t) for _,_,_,steps in runs for t in steps[::stride]})
    if not reads:
        return []
    cameras = ("front", *(arm+"_wrist" for arm in arms))
    raw = indices[reads]
    with closing(data.synchronized_frames_at(episode, cameras, raw)) as stream:
        pixels = [rgb_views(cameras, images) for _,images in stream]
    if len(pixels) != len(raw):
        raise ValueError(f"Incomplete synchronized RGB for episode {episode}")
    detections = dict(zip(reads, detector.measure(np.stack(pixels)), strict=True))
    rows = []
    for i, arm, skill, steps in runs:
        joints = slice(6*i, 6*i+6)
        origin = q[steps[0],joints]
        prev = np.zeros(6, dtype=np.float32)
        history = deque(maxlen=HISTORY)
        for tick, t in enumerate(steps):
            if tick % stride == 0:
                objects = detections[t][[0, i+1]]
            current, target = q[t,joints], u[t,joints]
            history.append(frame(objects, current, origin, prev, task, arm, skill, tick))
            action = encode_action(current, target)
            rows.append((window(list(history)), action, target-current, episode, SKILLS.index(skill), i, tick))
            prev = action
    return rows


def pack(rows):
    if not rows:
        raise ValueError("No contact ticks in the demonstration split")
    return {name:np.asarray(col, dtype=np.float32 if i < 3 else np.int32)
            for i, (name,col) in enumerate(zip(FIELDS, zip(*rows), strict=True))}


def load_or_extract(root, task, dataset, calibration, vision, seed, stride, cache, reuse, device):
    data = EaiDataset(dataset, task=task)
    splits = {k:list(v) for k,v in split_episodes(data.episodes, seed).items()}
    from . import model
    import embodied_project.strategies.hybrid.demonstrations as phases
    contract = dict(version=1, task=task, dataset_sha256=data_fingerprint(dataset),
        calibration_sha256=digest(calibration), vision_sha256=digest(vision), dataset_splits=splits,
        camera_stride=stride, history=HISTORY, frame_size=FRAME_SIZE, limits_rad=np.asarray(ACTION_LIMITS).tolist(),
        feature_code_sha256={p.name:digest(p) for p in (Path(__file__), Path(model.__file__), Path(phases.__file__))})
    existing = reuse or (cache if cache.exists() else None)
    if existing:
        with np.load(existing, allow_pickle=False) as saved:
            if json.loads(str(saved["metadata"])) != contract:
                raise ValueError(f"{existing}: feature cache differs from the requested data, split or sensor contract")
            groups = {s:{k:saved[f"{s}_{k}"] for k in FIELDS} for s in ("train", "validation")}
        return groups, contract, existing
    detector = load_detector(vision, device)
    conversion = JointCalibration.from_file(calibration, TASKS[task])
    groups = {}
    for part in ("train", "validation"):
        rows = []
        for number, ident in enumerate(splits[part], 1):
            rows.extend(episode_rows(data, ident, conversion, detector, stride))
            if number % 20 == 0 or number == len(splits[part]):
                print(f"EAI {part} {number}/{len(splits[part])} episodes, {len(rows)} contact ticks", flush=True)
        groups[part] = pack(rows)
    arrays = {f"{s}_{k}":v for s,group in groups.items() for k,v in group.items()}
    with NamedTemporaryFile("wb", dir=cache.parent, suffix=".npz", delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.savez_compressed(stream, metadata=np.array(json.dumps(contract)), **arrays)
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    pending.replace(cache)
    return groups, contract, cache


def validate_split(part, ids, task):
    n = len(part["obs"])
    if (part["obs"].shape != (n,HISTORY,FRAME_SIZE) or part["actions"].shape != (n,6) or n == 0
            or part["delta_rad"].shape != (n,6) or any(len(part[k]) != n for k in FIELDS)
            or not np.isfinite(part["obs"]).all() or not np.isfinite(part["delta_rad"]).all()
            or not set(part["episode"]).issubset(ids) or not set(part["skill"]).issubset(range(len(SKILLS)))
            or not set(part["arm"]).issubset(range(len(TASKS[task].arms)))):
        raise ValueError("Invalid real demonstration arrays or trajectory split")
    np.testing.assert_allclose(part["actions"], np.clip(part["delta_rad"]/ACTION_LIMITS, -1, 1), atol=2e-6)


def template_actions(train, val):
    # Fit only training actions, stratified by skill, arm and elapsed tick. Use the
    # nearest observed training tick if a validation phase lasts longer.
    out = np.zeros_like(val["actions"])
    for skill,arm in set(zip(val["skill"].tolist(), val["arm"].tolist())):
        a = (train["skill"] == skill) & (train["arm"] == arm)
        b = (val["skill"] == skill) & (val["arm"] == arm)
        if not a.any():
            continue
        clocks = np.unique(train["tick"][a])
        target = np.stack([np.median(train["actions"][a & (train["tick"] == t)], axis=0) for t in clocks])
        nearest = np.abs(val["tick"][b,None] - clocks[None]).argmin(axis=1)
        out[b] = target[nearest]
    return out


def real_metrics(group, predictions, template):
    limits = np.asarray(ACTION_LIMITS)
    target = group["delta_rad"]
    errors = dict(actor_mae_rad=np.abs(predictions*limits-target), hold_mae_rad=np.abs(target),
                  time_template_mae_rad=np.abs(template*limits-target),
                  target_outside_limits_fraction=np.abs(target)>limits,
                  clipping_floor_mae_rad=np.maximum(np.abs(target)-limits, 0))
    def summarize(mask):
        values = {k:v[mask].mean(axis=0, dtype=np.float64) for k,v in errors.items()}
        return dict(ticks=int(mask.sum()), episodes=len(np.unique(group["episode"][mask])),
                    **{k:float(v.mean()) for k,v in values.items()},
                    by_joint={joint:{k:float(v[i]) for k,v in values.items()} for i,joint in enumerate(JOINT_NAMES)})
    return dict(all=summarize(np.ones(len(target), dtype=bool)),
                by_skill={name:summarize(group["skill"] == i) for i,name in enumerate(SKILLS) if (group["skill"] == i).any()})


def simulation_arrays(path, task, stride, vision_sha256):
    with np.load(path, allow_pickle=False) as data:
        for name,expected in (("task",task), ("camera_stride",stride), ("vision_sha256",vision_sha256)):
            if name in data and data[name].item() != expected:
                raise ValueError(f"Simulation demonstrations use a different {name}")
        if ("val_windows" in data) != ("val_actions" in data):
            raise ValueError("Supply both validation arrays or neither")
        result = {}
        for split,prefix in (("train", ""), ("validation", "val_")):
            if prefix + "windows" not in data and prefix:
                continue
            x, y = data[prefix+"windows"], data[prefix+"actions"]
            if (x.ndim != 3 or x.shape[1:] != (HISTORY, FRAME_SIZE) or y.shape != (len(x),6) or not len(x)
                    or not np.isfinite(x).all() or not np.isfinite(y).all() or np.abs(y).max() > 1.000001):
                raise ValueError("Invalid simulation windows or normalized six-joint labels")
            result[split] = dict(obs=np.asarray(x, np.float32), actions=np.asarray(y, np.float32))
        if "seeds" in data and "val_seeds" in data and set(np.ravel(data["seeds"])) & set(np.ravel(data["val_seeds"])):
            raise ValueError("Simulation training and validation seeds overlap")
    return result


@torch.inference_mode()
def predict(actor, x):
    actor.eval()
    return torch.cat([actor(batch) for batch in x.split(512)])


def fit(args):
    if (args.camera_stride < 1 or args.epochs < 1 or args.batch_size < 2 or args.learning_rate <= 0
            or not 0 < args.sim_fraction < 1):
        raise ValueError("Invalid camera cadence or BC optimizer settings")
    root = args.root.resolve()
    task, stride, out = args.task, args.camera_stride, args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not args.cache_only and any((out / name).exists() for name in ("initial.pt", "bc.pt", "fit.json")):
        raise FileExistsError(f"Use a new BC fit directory: {out}")
    device = select_device(args.device)
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dataset = root / (args.dataset or f"datasets/eai/{task}")
    calibration = root / (args.calibration or f"configs/calibration/{'sort' if task=='sort' else 'lift'}-sim-nominal.json")
    vision = (root / args.vision).resolve()
    start = monotonic()
    real, contract, cache = load_or_extract(root, task, dataset, calibration, vision, args.seed, stride,
                                            out/"real_features.npz", args.reuse_features, device)
    for s in ("train", "validation"):
        validate_split(real[s], contract["dataset_splits"][s], task)
    feature_seconds = monotonic() - start
    if args.cache_only:
        return cache
    sim = simulation_arrays(args.sim_features, task, stride, contract["vision_sha256"]) if args.sim_features else {}
    sources = {"real":real, **({"simulation":sim} if sim else {})}
    datasets = {name:{s:tuple(torch.as_tensor(g[k], device=device) for k in ("obs","actions"))
                      for s,g in groups.items()} for name,groups in sources.items()}
    requested_vision = root / args.vision
    vision_ref = requested_vision.relative_to(root).as_posix() if requested_vision.is_relative_to(root) else str(vision)
    options = dict(task=task, vision=vision_ref,
                   vision_sha256=contract["vision_sha256"], camera_stride=stride,
                   planner_sha256=digest(root / f"configs/policies/{task}.json"))
    parent = digest(args.initial) if args.initial else None
    if args.initial:
        actor, initial_meta = load_actor(args.initial, task=task, device=device, vision_sha256=contract["vision_sha256"])
        if initial_meta["camera_stride"] != stride or initial_meta["planner_sha256"] != options["planner_sha256"]:
            raise ValueError("Initial actor uses a different visual cadence or planner")
    else:
        actor = ContactActor().to(device)
    initial = out / "initial.pt"
    save_actor(initial, actor, stage="bc_initial", parent_sha256=parent, **options)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    parent = parent or digest(initial)
    history, best_score, best_state, best_epoch = [], float("inf"), None, None
    x, y = datasets["real"]["train"]
    real_batch = max(1, min(args.batch_size-1, round(args.batch_size*(1-args.sim_fraction)))) if sim else args.batch_size
    sampled = {"real":0, "simulation":0}
    start = monotonic()
    with (out/"metrics.jsonl").open("x", encoding="utf-8") as stream:
        for epoch in range(args.epochs+1):
            loss_sum = draws = 0
            if epoch:
                actor.train()
                for ids in np.array_split(rng.permutation(len(x)), (len(x)+real_batch-1)//real_batch):
                    idx = torch.as_tensor(ids, device=device)
                    xb, yb = x[idx], y[idx]
                    sampled["real"] += len(ids)
                    if sim:
                        sx, sy = datasets["simulation"]["train"]
                        n = max(1, round(len(ids) * args.sim_fraction/(1-args.sim_fraction)))
                        j = torch.as_tensor(rng.integers(len(sx), size=n), device=device)
                        xb, yb = torch.cat((xb,sx[j])), torch.cat((yb,sy[j]))
                        sampled["simulation"] += n
                    loss = F.smooth_l1_loss(actor(xb), yb, beta=.1)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.)
                    optimizer.step()
                    loss_sum += float(loss.detach())*len(xb)
                    draws += len(xb)
            scores = {name:float((predict(actor, groups["validation"][0])-groups["validation"][1]).abs().mean())
                      for name,groups in datasets.items() if "validation" in groups}
            score = float(np.mean(list(scores.values())))
            if not np.isfinite(score):
                raise ValueError("Nonfinite BC validation error")
            if score < best_score:
                best_score, best_state, best_epoch = score, deepcopy(actor.state_dict()), epoch
            record = dict(epoch=epoch, mean_train_huber=loss_sum/draws if draws else None,
                          validation_normalized_mae=scores, selected_score=score)
            history.append(record)
            print(json.dumps(record), file=stream, flush=True)
            if epoch == 0 or epoch % 5 == 0 or epoch == args.epochs:
                print(json.dumps(record), flush=True)
    actor.load_state_dict(best_state)
    actor.eval()
    output = out/"bc.pt"
    save_actor(output, actor, stage="bc", parent_sha256=parent, **options)
    real_scores = {}
    for s, group in real.items():
        preds = predict(actor, datasets["real"][s][0]).cpu().numpy()
        real_scores[s] = real_metrics(group, preds, template_actions(real["train"], group))
    real_ids = {s:np.unique(g["episode"]).tolist() for s,g in real.items()}
    if set(real_ids["train"]) & set(real_ids["validation"]):
        raise ValueError("Demonstration trajectories overlap")
    source_counts = {name:{s:len(group["actions"]) for s,group in groups.items()} for name,groups in sources.items()}
    report = dict(task=task, seed=args.seed, camera_stride=stride, features_file=str(cache),
        features_sha256=digest(cache), source_manifest=contract, used_real_episode_ids=real_ids,
        source_ticks=source_counts, sampled_training_ticks=sampled, epochs=args.epochs, best_epoch=best_epoch,
        selection="lowest mean validation normalized MAE over available domains; epoch zero included",
        initial_sha256=digest(initial), parent_sha256=parent, actor_sha256=digest(output),
        sim_features_sha256=digest(args.sim_features) if sim else None, parameters=sum(p.numel() for p in actor.parameters()),
        bc_optimized_parameters=sum(p.numel() for name,p in actor.named_parameters() if not name.startswith("log_std.")),
        variance_head="preserved for subsequent stochastic SAC optimization",
        baselines={"hold":"zero command delta from same-frame measured joint positions",
                   "time_template":"training median bounded delta by skill, arm and elapsed tick, nearest training tick"},
        real=real_scores, selected_validation_normalized_mae=history[best_epoch]["validation_normalized_mae"],
        feature_seconds=feature_seconds, fit_seconds=monotonic()-start)
    write_json(out/"fit.json", report)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--task", required=True, choices=("lift","stack","sort"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto","cpu","cuda"))
    parser.add_argument("--camera-stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--reuse-features", type=Path)
    parser.add_argument("--sim-features", type=Path)
    parser.add_argument("--sim-fraction", type=float, default=.5)
    parser.add_argument("--initial", type=Path)
    print(fit(parser.parse_args()), flush=True)


if __name__ == "__main__":
    main()
