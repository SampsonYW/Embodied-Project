"""Fit task- and arm-specific metric readouts with scene-disjoint validation."""
import argparse
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.grasp_vision.model import GRID_HW, RED_FEATURES, ViewFeatures
from embodied_project.strategies.grasp_vision.train import (
    distance_summary, scan_splits, scene_probabilities, visibility_summary,
)
from embodied_project.strategies.structured.vision import load_detector
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT, write_json
from .vision import ARM_COLORS, EncodedView, TaskVision, lift_vision, save_checkpoint, task_colors, write_bundle


FIELDS = ("front", "wrist", "q", "front_xy", "wrist_rel", "visible", "front_visible", "seed", "strength",
          "phase", "active_arm", "planner_query")
RULE = ("Strong validation layouts, each layout equal weight. In each error distribution use "
        "the mean of its median and P90 in mm. Front means over colors at planner queries (40%). "
        "Wrist means over supported arm/color pairs at local decisions (60%): visible frames "
        "80%, all frames 20%. Stack green's operational target is placement. No blind scores used.")


def read_scene(shard, task):
    colors, arms, n = task_colors(task), TASKS[task].arms, shard.rows
    with np.load(shard.path, allow_pickle=False) as f:
        if (str(f["format"].item()) != "metric_contact_rgb_supervision_v1" or str(f["task"].item()) != task
                or tuple(f["arms"].tolist()) != arms or tuple(f["colors"].tolist()) != colors):
            raise ValueError(f"Wrong task, camera order, or color order in {shard.path}")
        arrays = {key: f[key] for key in FIELDS}
    a, c = len(arms), len(colors)
    shapes = {"front": (3, *IMAGE_HW), "wrist": (a, 3, *IMAGE_HW), "q": (a, 6),
              "front_xy": (c, 2), "wrist_rel": (a, c, 3), "visible": (a, c), "front_visible": (c,)}
    for key, value in arrays.items():
        if value.shape != (n, *shapes.get(key, ())):
            raise ValueError(f"Invalid {key} shape in {shard.path}: {value.shape}")
        if key in ("front", "wrist"):
            if value.dtype != np.uint8:
                raise ValueError(f"Expected uint8 RGB in {shard.path}")
        elif not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key} in {shard.path}")
    for key in ("visible", "front_visible", "planner_query"):
        if not np.isin(arrays[key], (0, 1)).all():
            raise ValueError(f"Invalid binary field {key} in {shard.path}")
    if set(np.unique(arrays["seed"]).tolist()) != shard.seeds:
        raise ValueError(f"Scene IDs changed during feature extraction: {shard.path}")
    return arrays


def batches(shards, task, size):
    blocks, filled = [], 0
    for shard in shards:
        values = read_scene(shard, task)
        pos = 0
        while pos < shard.rows:
            take = min(size - filled, shard.rows - pos)
            blocks.append({k: v[pos:pos + take] for k, v in values.items()})
            pos += take
            filled += take
            if filled == size:
                yield {k: np.concatenate([b[k] for b in blocks]) for k in FIELDS}
                blocks, filled = [], 0
    if blocks:
        yield {k: np.concatenate([b[k] for b in blocks]) for k in FIELDS}


class Cache:
    def __init__(self, n, task):
        self.n, self.task = n, task
        self.arms, self.colors = TASKS[task].arms, task_colors(task)
        self.meta, self.views = {}, {}
        for name in ("front", *self.arms):
            self.views[name] = EncodedView(torch.empty((n, 195, *GRID_HW), dtype=torch.float16),
                torch.empty((n, len(self.colors), *GRID_HW), dtype=torch.float16),
                torch.empty((n, len(self.colors), RED_FEATURES), dtype=torch.float32))

    def feature(self, camera, color, rows, device):
        index = self.colors.index(color)
        context, masks, moments = self.views[camera]
        base = context[rows].to(device)
        mask = masks[rows, index:index + 1].to(device)
        return ViewFeatures(torch.cat((base, mask), 1), moments[rows, index].to(device))

    def joints(self, arm, rows, device):
        return torch.as_tensor(self.meta["q"][rows, self.arms.index(arm)], device=device, dtype=torch.float32)


@torch.no_grad()
def cache(model, shards, size, name):
    data = Cache(sum(s.rows for s in shards), model.task)
    pos = 0
    for batch in batches(shards, model.task, size):
        length = len(batch["seed"])
        ids = slice(pos, pos + length)
        for idx, camera in enumerate(("front", *data.arms)):
            rgb = batch["front"] if camera == "front" else batch["wrist"][:, idx - 1]
            encoded = model.encode_rgb(torch.from_numpy(rgb))
            for target, value in zip(data.views[camera], encoded, strict=True):
                target[ids].copy_(value)
        for key in FIELDS[2:]:
            value = batch[key]
            if key not in data.meta:
                data.meta[key] = np.empty((data.n, *value.shape[1:]), dtype=value.dtype)
            data.meta[key][ids] = value
        pos += length
    print(json.dumps({"cache": name, "frames": data.n, "scenes": len(np.unique(data.meta["seed"])),
                      "task": model.task}), flush=True)
    return data


def working_masks(data, arm, color):
    m = data.meta
    active = m["active_arm"] == ARM_INDEX[arm]
    pick, place = active & np.isin(m["phase"], (1, 2)), active & np.isin(m["phase"], (5, 6))
    relevant = place if data.task == "stack" and color == "green" else pick | place
    return pick, place, relevant


def role_data(data, camera, color):
    m, c = data.meta, data.colors.index(color)
    if camera == "front":
        initial = m["phase"] == -1
        replan = m["planner_query"].astype(bool) & ~initial
        local = np.isin(m["phase"], (1, 2, 5, 6)) & ~(initial | replan)
        p = scene_probabilities(m, [(.48, initial), (.12, replan), (.32, local),
                                    (.08, ~(initial | replan | local))])
        return m["front_xy"][:, c], p, None, None
    a = data.arms.index(camera)
    visible = m["visible"][:, a, c].astype(bool)
    pick, place, relevant = working_masks(data, camera, color)
    # Green is the support during Stack place. Retain far green views from the
    # pick for calibrated absence and recovery, without drowning its near views.
    if data.task == "stack" and color == "green":
        wp, wl = .12, .66
    else:
        wp, wl = .39, .39
    ordinary = ~(pick | place)
    p = scene_probabilities(m, [(wp, pick & visible), (wl, place & visible), (.13, ordinary & visible),
                                (.07, ~visible & (pick | place)), (.02, ~visible & ordinary)])
    pv = scene_probabilities(m, [(.75, relevant), (.25, ~relevant)])
    return m["wrist_rel"][:, a, c], p, visible, pv


def role_heads(model):
    heads = {("front", c): module for c, module in model.front_heads.items()}
    for arm, head in model.wrist_heads.items():
        heads.update({(arm, c): module for c, module in head.items()})
    return heads


@torch.no_grad()
def normalize(head, value, p):
    center = np.average(value, axis=0, weights=p)
    scale = np.sqrt(np.average((value - center) ** 2, axis=0, weights=p)).clip(.015, .30)
    head.center.copy_(torch.as_tensor(center))
    head.scale.copy_(torch.as_tensor(scale))


def average_role_loss(prediction, truth):
    return F.smooth_l1_loss(prediction / .03, truth / .03, beta=.005 / .03)


def fit_epoch(model, data, roles, optimizer, rng, size, steps, device):
    model.train()
    heads = role_heads(model)
    totals = {key: torch.zeros((), device=device) for key in heads}
    for _ in range(steps):
        losses, front_loss, wrist_loss = {}, [], []
        for (camera, color), (target, p, truth_vis, pv) in roles.items():
            head = heads[camera, color]
            ids = rng.choice(data.n, size, p=p)
            truth = torch.as_tensor(target[ids], device=device, dtype=torch.float32)
            if camera == "front":
                predicted = head(data.feature(camera, color, ids, device))
                loss = average_role_loss(predicted, truth)
                front_loss.append(loss)
            else:
                vis_ids = rng.choice(data.n, size, p=pv)
                both = np.concatenate((ids, vis_ids))
                predicted, logit = head(data.feature(camera, color, both, device), data.joints(camera, both, device))
                classification = F.binary_cross_entropy_with_logits(logit[size:],
                    torch.as_tensor(truth_vis[vis_ids], device=device, dtype=torch.float32))
                loss = average_role_loss(predicted[:size], truth) + .35 * classification
                wrist_loss.append(loss)
            losses[camera, color] = loss
        optimizer.zero_grad(set_to_none=True)
        (torch.stack(front_loss).mean() + torch.stack(wrist_loss).mean()).backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 5.)
        optimizer.step()
        for key, loss in losses.items():
            totals[key] += loss.detach()
    return {"/".join(k): float(v.item() / steps) for k, v in totals.items()}


def criterion(summary):
    if not summary["frames"]:
        return None
    return .5 * (summary["seed_balanced_median_mm"] + summary["seed_balanced_p90_mm"])


@torch.inference_mode()
def evaluate(model, data, size, device):
    model.eval()
    predictions = {}
    for (camera, color), head in role_heads(model).items():
        positions, prob = [], []
        for start in range(0, data.n, size):
            ids = slice(start, start + size)
            features = data.feature(camera, color, ids, device)
            if camera == "front":
                positions.append(head(features).cpu().numpy())
            else:
                pos, logit = head(features, data.joints(camera, ids, device))
                positions.append(pos.cpu().numpy())
                prob.append(logit.sigmoid().cpu().numpy())
        predictions[camera, color] = (np.concatenate(positions), np.concatenate(prob) if prob else None)
    return summarize_predictions(data, predictions)


def summarize_predictions(data, predictions):
    """One metric definition for the fit's validation and the frozen blind run."""
    m = data.meta
    seed, qmask = m["seed"], m["planner_query"].astype(bool) | (m["phase"] == -1)
    strong = np.isclose(m["strength"], 1.)
    groups, primary, front_scores, wrist_scores = {}, {}, [], []
    for (camera, color), (positions, prob) in predictions.items():
        c = data.colors.index(color)
        data_key = f"{camera}/{color}"
        if camera == "front":
            targets, visible = m["front_xy"][:, c], m["front_visible"][:, c].astype(bool)
            subsets = {"all": np.ones(data.n, bool), "initial": m["phase"] == -1, "planner": qmask,
                       "second_plan": m["phase"] == -2, "visible": visible}
        else:
            a = data.arms.index(camera)
            targets, visible = m["wrist_rel"][:, a, c], m["visible"][:, a, c].astype(bool)
            pick, place, relevant = working_masks(data, camera, color)
            subsets = {"pick": pick, "place": place, "relevant": relevant, "relevant_visible": relevant & visible,
                       "relevant_hidden": relevant & ~visible, "pick_visible": pick & visible,
                       "place_visible": place & visible}
        errors = 1000 * np.linalg.norm(positions - targets, axis=1)
        role_groups = {}
        for level in np.unique(m["strength"]):
            at = np.isclose(m["strength"], level)
            subgroup = {name: distance_summary(errors, seed, at & mask) for name, mask in subsets.items()}
            if camera != "front":
                subgroup["visibility"] = visibility_summary(prob, visible, seed, at & relevant)
            role_groups[f"{level:.2f}"] = subgroup
        groups[data_key] = role_groups
        if camera == "front":
            summary = distance_summary(errors, seed, strong & qmask)
            front_scores.append(criterion(summary))
            primary[data_key] = summary
        else:
            all_rel = distance_summary(errors, seed, strong & relevant)
            vis_rel = distance_summary(errors, seed, strong & relevant & visible)
            both = (criterion(all_rel), criterion(vis_rel))
            wrist_scores.append(None if None in both else .2 * both[0] + .8 * both[1])
            primary[data_key] = {"all": all_rel, "visible": vis_rel,
                "visibility": visibility_summary(prob, visible, seed, strong & relevant)}
    score = None if None in (front_scores + wrist_scores) else float(.4 * np.mean(front_scores) + .6 * np.mean(wrist_scores))
    return {"selection_score_mm": score, "primary": primary, "by_strength": groups}


def inherit_lift(model, checkpoint, split_seeds, detector_sha, blind_seeds):
    record = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (record.get("format") != lift_vision.FORMAT or record.get("schema") != lift_vision.SCHEMA or
            record["detector_sha256"] != detector_sha):
        raise ValueError("Lift initialization needs the matching published metric head and encoder")
    legacy = lift_vision.GraspVision()
    legacy.load_state_dict(record["network"])
    for (camera, _), head in role_heads(model).items():
        source = legacy.front_head if camera == "front" else legacy.wrist_head
        head.network.load_state_dict(source.state_dict())
    inherited = record["split_seeds"]
    for split in ("training", "validation"):
        split_seeds[split] = sorted(set(split_seeds[split]) | set(inherited[split]))
    if (set(split_seeds["training"]) & set(split_seeds["validation"]) or
            set(blind_seeds) & (set(split_seeds["training"]) | set(split_seeds["validation"]))):
        raise ValueError("Lift ancestor scene IDs overlap another split of the new visual task")


def run(args):
    if min(args.epochs, args.batch_size, args.encode_batch_size) < 1 or args.learning_rate <= 0:
        raise ValueError("Use positive epochs, batch sizes and learning rate")
    if args.steps_per_epoch is not None and args.steps_per_epoch <= 0:
        raise ValueError("Steps per epoch must be positive")
    started = monotonic()
    root = args.root.resolve()
    output = (root / args.output).resolve()
    output.mkdir(exist_ok=True, parents=True)
    if any((output / name).exists() for name in ("best.pt", "last.pt", "metrics.jsonl", "bundle.json")):
        raise FileExistsError(f"Choose a fresh metric vision fit output: {output}")
    device = select_device(args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    shards, all_seeds = scan_splits(root / args.data)
    split_seeds = {s: all_seeds[s].copy() for s in ("training", "validation")}
    detector_path = root / args.detector
    detector_sha = digest(detector_path)
    model = TaskVision(args.task, load_detector(detector_path, "cpu"))
    if args.lift_init:
        inherit_lift(model, root / args.lift_init, split_seeds, detector_sha, all_seeds["blind"])
    write_json(output / "split_seeds.json", split_seeds)
    write_json(output / "config.json", {"task": args.task, "data": str(args.data), "detector_sha256": detector_sha,
               "lift_init_sha256": digest(root / args.lift_init) if args.lift_init else None, "selection": RULE,
               "direct_scenes": {s: len(all_seeds[s]) for s in all_seeds}, "epochs": args.epochs,
               "batch_size": args.batch_size, "encode_batch_size": args.encode_batch_size,
               "optimizer": "AdamW", "learning_rate": args.learning_rate, "seed": args.seed})
    model.to(device)
    training = cache(model, shards["training"], args.encode_batch_size, "training")
    validation = cache(model, shards["validation"], args.encode_batch_size, "validation")
    cache_seconds = monotonic() - started
    heads = role_heads(model)
    roles = {k: role_data(training, *k) for k in heads}
    for key, head in heads.items():
        normalize(head, roles[key][0], roles[key][1])
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.learning_rate / 10)
    steps = args.steps_per_epoch or max(16, math.ceil(training.n / args.batch_size))
    best = None
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            tick = monotonic()
            losses = fit_epoch(model, training, roles, optimizer, rng, args.batch_size, steps, device)
            schedule.step()
            metrics = evaluate(model, validation, args.batch_size, device)
            score = metrics["selection_score_mm"]
            row = {"epoch": epoch, "seconds": monotonic() - tick, "loss": losses, **metrics}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            args_ckpt = dict(detector_sha256=detector_sha, split_seeds=split_seeds,
                             epoch=epoch, validation={"selection": RULE, "score_mm": score})
            save_checkpoint(output / "last.pt", model, **args_ckpt)
            if score is not None and (best is None or score < best["score_mm"]):
                best = {"epoch": epoch, "score_mm": score}
                save_checkpoint(output / "best.pt", model, **args_ckpt)
                write_json(output / "best_validation.json", row)
            print(json.dumps({"task": args.task, "epoch": epoch, "seconds": row["seconds"], "score_mm": score,
                              "best": best, "primary": metrics["primary"]}), flush=True)
    report = {"best": best, "selection": RULE, "cache_seconds": cache_seconds, "seconds": monotonic() - started,
              "training_frames": training.n, "validation_frames": validation.n, "steps_per_epoch": steps}
    write_json(output / "summary.json", report)
    if best is None:
        raise ValueError("No eligible strong validation cohort for every required color/arm. Inspect metrics.jsonl; "
                         "last.pt is diagnostic only. Collect held-out active, visible local decisions.")
    write_bundle(root, output / "best.pt", output / "bundle.json")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--task", choices=tuple(ARM_COLORS), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lift-init", type=Path, help="Optional published Lift head initialization")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--encode-batch-size", type=int, default=32)
    p.add_argument("--steps-per-epoch", type=int)
    p.add_argument("--learning-rate", type=float, default=.001)
    p.add_argument("--seed", type=int, default=31781)
    print(json.dumps(run(p.parse_args()), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
