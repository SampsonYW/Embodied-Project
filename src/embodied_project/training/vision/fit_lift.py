"""Fit metric RGB heads using scene-separated Lift supervision."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.artifacts import digest
from embodied_project.workspace import write_json
from embodied_project.policy.contract import IMAGE_HW
from embodied_project.perception.wrist.lift import (
    CONTEXT_CHANNELS, GRID_HW, RED_FEATURES, GraspVision, ViewFeatures, save_model,
)


META = {"q": (6,), "front_xy": (2,), "wrist_rel": (3,), "visible": (),
        "seed": (), "strength": (), "phase": ()}
SELECTION = ("For strong validation scenes, average scene-balanced median and P90 in mm "
             "within each cohort. Weight initial front XY by 0.50, visible contact wrist "
             "XYZ by 0.30 and all contact wrist XYZ by 0.20.")


@dataclass
class Shard:
    path: Path
    rows: int
    seeds: set


def scan_splits(root):
    inventory = {}
    seeds = {}
    for split in ("training", "validation", "blind"):
        inventory[split], seeds[split] = [], set()
        for path in sorted((root / split).glob("*.npz")):
            # NPZ members decompress independently. Blind images and targets
            # are never opened here or passed into the training program.
            with np.load(path, allow_pickle=False) as archive:
                scene = archive["seed"]
            if scene.ndim != 1 or not len(scene) or scene.dtype.kind not in "iu":
                raise ValueError(f"Invalid per-frame scene IDs in {path}")
            unique = set(map(int, np.unique(scene)))
            repeated = seeds[split] & unique
            if repeated:
                raise ValueError(f"Scene IDs repeated in multiple {split} shards: {sorted(repeated)[:8]}")
            seeds[split].update(unique)
            inventory[split].append(Shard(path, len(scene), unique))
        if split != "blind" and not inventory[split]:
            raise ValueError(f"No scene shards in {root / split}")
    for first, second in (("training", "validation"), ("training", "blind"), ("validation", "blind")):
        overlap = seeds[first] & seeds[second]
        if overlap:
            raise ValueError(f"{first} / {second} scene overlap: {sorted(overlap)[:8]}")
    return inventory, {name: sorted(ids) for name, ids in seeds.items()}


def read_shard(shard):
    with np.load(shard.path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ("front", "wrist", *META)}
    for camera in ("front", "wrist"):
        value = arrays[camera]
        if value.dtype != np.uint8 or value.shape != (shard.rows, 3, *IMAGE_HW):
            raise ValueError(f"Expected uint8 NCHW RGB in {shard.path}:{camera}")
    for key, suffix in META.items():
        value = arrays[key]
        if value.shape != (shard.rows, *suffix) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key} in {shard.path}")
    if not np.isin(arrays["visible"], (0, 1)).all():
        raise ValueError(f"Expected binary wrist visibility in {shard.path}")
    if set(map(int, np.unique(arrays["seed"]))) != shard.seeds:
        raise ValueError(f"Scene IDs changed after split audit: {shard.path}")
    return arrays


def raw_batches(shards, batch_size):
    blocks, filled = [], 0
    for shard in shards:
        values = read_shard(shard)
        pos = 0
        while pos < shard.rows:
            count = min(batch_size - filled, shard.rows - pos)
            blocks.append({key: value[pos:pos + count] for key, value in values.items()})
            filled += count
            pos += count
            if filled == batch_size:
                yield {key: np.concatenate([block[key] for block in blocks]) for key in values}
                blocks, filled = [], 0
    if blocks:
        yield {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}


class CachedData:
    def __init__(self, rows):
        self.rows = rows
        def allocate():
            return ViewFeatures(torch.empty((rows, CONTEXT_CHANNELS, *GRID_HW), dtype=torch.float16),
                                torch.empty((rows, RED_FEATURES), dtype=torch.float32))
        self.front = allocate()
        self.wrist = allocate()
        self.meta = {}

    def view(self, name, indices, device):
        context, red = getattr(self, name)
        return ViewFeatures(context[indices].to(device), red[indices].to(device))

    def values(self, name, indices, device):
        return torch.as_tensor(self.meta[name][indices], device=device, dtype=torch.float32)


@torch.no_grad()
def cache_split(model, shards, batch_size, name):
    data = CachedData(sum(s.rows for s in shards))
    pos = 0
    for batch in raw_batches(shards, batch_size):
        length = len(batch["seed"])
        indices = slice(pos, pos + length)
        for camera in ("front", "wrist"):
            features = model.encode_rgb(torch.from_numpy(batch[camera]))
            target = getattr(data, camera)
            target.context[indices].copy_(features.context)
            target.red[indices].copy_(features.red)
        for key in META:
            if key not in data.meta:
                data.meta[key] = np.empty((data.rows, *META[key]), dtype=batch[key].dtype)
            data.meta[key][indices] = batch[key]
        pos += length
    print(json.dumps({"cached": name, "frames": data.rows,
                      "scenes": len(np.unique(data.meta["seed"]))}), flush=True)
    return data


def scene_probabilities(meta, groups):
    """Each nonempty stratum shares mass equally across strength and then scene."""
    weights = np.zeros(len(meta["seed"]), dtype=np.float64)
    for mass, mask in groups:
        indices = np.flatnonzero(mask)
        if not len(indices):
            continue
        strengths = np.unique(meta["strength"][indices])
        for strength in strengths:
            selected = indices[meta["strength"][indices] == strength]
            scenes, inverse, counts = np.unique(meta["seed"][selected], return_inverse=True, return_counts=True)
            weights[selected] += mass / (len(strengths) * len(scenes) * counts[inverse])
    if not weights.sum():
        raise ValueError("Sampling requires at least one scene")
    return weights / weights.sum()


def sampling(meta):
    initial = meta["phase"] == -1
    contact = np.isin(meta["phase"], (1, 2))
    visible = meta["visible"].astype(bool)
    front = scene_probabilities(meta, [(0.80, initial), (0.20, ~initial)])
    wrist = scene_probabilities(meta, [(0.80, contact & visible), (0.15, ~contact & visible),
                                      (0.05, ~visible)])
    visibility = scene_probabilities(meta, [(0.80, contact), (0.20, ~contact)])
    return front, wrist, visibility


@torch.no_grad()
def set_target_scales(model, training, front_prob, wrist_prob):
    for field, prob, center, scale in (("front_xy", front_prob, model.front_center, model.front_scale),
                                       ("wrist_rel", wrist_prob, model.wrist_center, model.wrist_scale)):
        value = training.meta[field]
        mean = np.average(value, axis=0, weights=prob)
        std = np.sqrt(np.average(np.square(value - mean), axis=0, weights=prob))
        center.copy_(torch.as_tensor(mean))
        scale.copy_(torch.as_tensor(np.clip(std, 0.015, 0.25)))


def fit_epoch(model, data, optimizer, probs, rng, batch_size, steps, device):
    model.train()
    sampled = [rng.choice(data.rows, (steps, batch_size), replace=True, p=p) for p in probs]
    total = torch.zeros(3, device=device)
    for front_ids, wrist_ids, vis_ids in zip(*sampled, strict=True):
        wrist_and_vis = np.concatenate([wrist_ids, vis_ids])
        front = model.front_from_features(data.view("front", front_ids, device))
        wrist, logits = model.wrist_from_features(data.view("wrist", wrist_and_vis, device),
                                                  data.values("q", wrist_and_vis, device))
        # Both regressions use metres. A 5 mm Huber transition limits the
        # contribution of far/out-of-view examples without hiding their errors.
        losses = torch.stack((
            F.smooth_l1_loss(front / 0.03, data.values("front_xy", front_ids, device) / 0.03,
                             beta=0.005 / 0.03),
            F.smooth_l1_loss(wrist[:batch_size] / 0.03, data.values("wrist_rel", wrist_ids, device) / 0.03,
                             beta=0.005 / 0.03),
            F.binary_cross_entropy_with_logits(logits[batch_size:], data.values("visible", vis_ids, device)),
        ))
        optimizer.zero_grad(set_to_none=True)
        (losses[0] + losses[1] + 0.35 * losses[2]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += losses.detach()
    return dict(zip(("front_huber", "wrist_huber", "visibility_bce"), (total / steps).tolist(), strict=True))


def distance_summary(error_mm, seed, mask):
    values, scenes = error_mm[mask], seed[mask]
    unique, inverse, counts = np.unique(scenes, return_inverse=True, return_counts=True)
    result = {"frames": len(values), "scenes": len(unique), "median_mm": None, "p90_mm": None,
              "seed_balanced_median_mm": None, "seed_balanced_p90_mm": None}
    if not len(values):
        return result
    result["median_mm"], result["p90_mm"] = map(float, np.quantile(values, (0.5, 0.9)))
    if np.all(counts == counts[0]):
        result["seed_balanced_median_mm"] = result["median_mm"]
        result["seed_balanced_p90_mm"] = result["p90_mm"]
    else:
        order = np.argsort(values)
        weight = 1.0 / counts[inverse[order]]
        cumulative = (np.cumsum(weight) - weight / 2) / weight.sum()
        result["seed_balanced_median_mm"], result["seed_balanced_p90_mm"] = map(
            float, np.interp([0.5, 0.9], cumulative, values[order]))
    return result


def visibility_summary(probs, actual, seed, mask):
    p, y = probs[mask], actual[mask].astype(bool)
    flag = p >= 0.5
    tp = int((flag & y).sum())
    tn = int((~flag & ~y).sum())
    fp = int((flag & ~y).sum())
    fn = int((~flag & y).sum())
    return {"frames": len(y), "scenes": len(np.unique(seed[mask])), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": (tp + tn) / len(y) if len(y) else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "false_positive_rate": fp / (tn + fp) if tn + fp else None,
            "brier": float(np.mean((p - y) ** 2)) if len(y) else None}


@torch.inference_mode()
def validate(model, data, device, batch_size):
    model.eval()
    predictions = []
    for start in range(0, data.rows, batch_size):
        ids = slice(start, start + batch_size)
        front = model.front_from_features(data.view("front", ids, device))
        wrist, logit = model.wrist_from_features(data.view("wrist", ids, device), data.values("q", ids, device))
        predictions.append(torch.cat((front, wrist, logit.sigmoid()[:, None]), dim=1).cpu().numpy())
    prediction = np.concatenate(predictions)
    meta = data.meta
    front = 1000 * np.linalg.norm(prediction[:, :2] - meta["front_xy"], axis=1)
    wrist = 1000 * np.linalg.norm(prediction[:, 2:5] - meta["wrist_rel"], axis=1)
    visible = meta["visible"].astype(bool)
    phase, seed, strength = meta["phase"], meta["seed"], meta["strength"]
    contact = np.isin(phase, (1, 2))
    strong = np.isclose(strength, 1.0)
    primary_masks = {"front_initial_strong": (front, strong & (phase == -1)),
                     "wrist_visible_contact_strong": (wrist, strong & contact & visible),
                     "wrist_contact_strong": (wrist, strong & contact)}
    primary = {name: distance_summary(errors, seed, choose)
               for name, (errors, choose) in primary_masks.items()}
    grouped = {}
    for level in sorted(np.unique(strength)):
        at = np.isclose(strength, level)
        grouped[f"{level:.2f}"] = {
            "front_all": distance_summary(front, seed, at),
            "front_initial": distance_summary(front, seed, at & (phase == -1)),
            "wrist_contact": distance_summary(wrist, seed, at & contact),
            "wrist_descent": distance_summary(wrist, seed, at & (phase == 1)),
            "wrist_closing": distance_summary(wrist, seed, at & (phase == 2)),
            "wrist_contact_visible": distance_summary(wrist, seed, at & contact & visible),
            "wrist_contact_hidden": distance_summary(wrist, seed, at & contact & ~visible),
            "visibility_all": visibility_summary(prediction[:, 5], visible, seed, at),
            "visibility_contact": visibility_summary(prediction[:, 5], visible, seed, at & contact),
        }
    score = None
    if all(group["frames"] for group in primary.values()):
        score = sum(weight * (primary[key]["seed_balanced_median_mm"] + primary[key]["seed_balanced_p90_mm"]) / 2
                    for key, weight in (("front_initial_strong", 0.50), ("wrist_visible_contact_strong", 0.30),
                                        ("wrist_contact_strong", 0.20)))
    per_scene = {}
    for name, (errors, choose) in primary_masks.items():
        per_scene[name] = {}
        for scene in np.unique(seed[choose]):
            vals = errors[choose & (seed == scene)]
            med, tail = map(float, np.quantile(vals, (0.50, 0.90)))
            per_scene[name][str(int(scene))] = {"n": len(vals), "median_mm": med, "p90_mm": tail}
    return {"selection_score_mm": score, "primary": primary, "by_strength": grouped,
            "visibility": visibility_summary(prediction[:, 5], visible, seed, np.ones(len(seed), dtype=bool))}, per_scene


def train(args):
    started = time.perf_counter()
    if min(args.epochs, args.batch_size, args.encode_batch_size) < 1 or args.learning_rate <= 0:
        raise ValueError("Epochs, batch sizes and learning rate must be positive")
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        raise ValueError("Expected at least one optimization step per epoch")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    for name in ("best.pt", "last.pt", "metrics.jsonl"):
        if (output / name).exists():
            raise FileExistsError(f"Metrics or weights already exist; choose a fresh output directory: {output / name}")
    shards, seeds = scan_splits(args.data)
    fit_seeds = {key: seeds[key] for key in ("training", "validation")}
    write_json(output / "split_seeds.json", fit_seeds)
    source_sha = digest(args.vision)
    config = {**vars(args), "data": str(args.data), "output": str(output), "vision": str(args.vision),
              "detector_sha256": source_sha, "selection_rule": SELECTION,
              "blind_seeds_checked_only": len(seeds["blind"]),
              "training_scenes": len(seeds["training"]), "validation_scenes": len(seeds["validation"])}
    write_json(output / "config.json", config)
    model = GraspVision.from_detector(args.vision).to(device)
    training = cache_split(model, shards["training"], args.encode_batch_size, "training")
    validation = cache_split(model, shards["validation"], args.encode_batch_size, "validation")
    cache_seconds = time.perf_counter() - started
    probs = sampling(training.meta)
    set_target_scales(model, training, probs[0], probs[1])
    steps = args.steps_per_epoch or max(16, math.ceil(training.rows / args.batch_size))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                          eta_min=0.1 * args.learning_rate)
    result = {"selection_rule": SELECTION, "cache_seconds": cache_seconds, "steps_per_epoch": steps,
              "training_frames": training.rows, "validation_frames": validation.rows,
              "best_epoch": None, "best_score_mm": None}
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            tick = time.perf_counter()
            loss = fit_epoch(model, training, optimizer, probs, rng, args.batch_size, steps, device)
            schedule.step()
            validated, per_scene = validate(model, validation, device, args.batch_size)
            score = validated["selection_score_mm"]
            row = {"epoch": epoch, "loss": loss, "seconds": time.perf_counter() - tick, **validated}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            checkpoint = {"split_seeds": fit_seeds, "detector_sha256": source_sha, "epoch": epoch,
                          "selection_score_mm": score}
            save_model(model, output / "last.pt", **checkpoint)
            if score is not None and (result["best_score_mm"] is None or score < result["best_score_mm"]):
                result.update(best_epoch=epoch, best_score_mm=score)
                save_model(model, output / "best.pt", **checkpoint)
                write_json(output / "best_validation.json", {**row, "per_scene_primary": per_scene})
            strong = validated["by_strength"].get("1.00", {})
            print(json.dumps({"epoch": epoch, "loss": loss, "seconds": row["seconds"],
                              "primary": validated["primary"], "strong_contact_visibility": strong.get("visibility_contact"),
                              "selection_score_mm": score, "best_epoch": result["best_epoch"]}), flush=True)
    result["seconds"] = time.perf_counter() - started
    write_json(output / "summary.json", result)
    if result["best_epoch"] is None:
        print("No best checkpoint selected: strong validation requires initial frames, contact frames "
              "and visible contact frames. The final epoch is available as last.pt.", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encode-batch-size", type=int, default=32)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=17801)
    print(json.dumps(train(parser.parse_args()), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
