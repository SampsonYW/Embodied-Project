"""Train the frozen-at-deployment precision readout on separate Stack oracle roll-in scenes."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.artifacts import digest
from embodied_project.training.vision.fit_lift import distance_summary, scene_probabilities, visibility_summary
from embodied_project.workspace import PROJECT_ROOT, write_json
from embodied_project.training.vision.placement_labels import FORMAT as DATA_FORMAT, coverage
from embodied_project.perception.stack_alignment import (
    AlignmentHead, FORMAT, Inputs, SCHEMA, StackAlignmentObserver,
)
from embodied_project.perception.wrist.sensor import MetricSensor


SELECTION = ("Independent validation fine-alignment ticks within one cube-width XY (30 mm) and "
             "20 mm absolute surface gap. Let Q be 0.5*(layout-balanced median+P90). Minimize "
             "0.45*Q(XY mm)/6 + 0.35*Q(abs gap mm)/3 + 0.20*natural layout-balanced Brier/0.25. "
             "Selection requires two readiness classes. Blind images are never opened.")


def audit(data, base_splits, exclusions):
    files, ids = {}, {}
    for split in ("training", "validation"):
        files[split], ids[split] = [], set()
        for path in sorted((data/split).glob("*.npz")):
            with np.load(path, allow_pickle=False) as f:
                if str(f["format"].item()) != DATA_FORMAT or str(f["split"].item()) != split:
                    raise ValueError(f"Unexpected alignment dataset format or split in {path}")
                seed = int(f["scene_seed"])
            if seed in ids[split]:
                raise ValueError(f"Repeated {split} alignment physical scene {seed}")
            ids[split].add(seed)
            files[split].append(path)
        if not files[split]:
            raise ValueError(f"No alignment scene shards under {data/split}")
    prior = set(base_splits["training"]) | set(base_splits["validation"]) | set(exclusions)
    overlap = ids["training"] & ids["validation"] | (ids["training"] | ids["validation"]) & prior
    if overlap:
        raise ValueError(f"Fine vision needs new scenes independent of the frozen base and reserved sets: {sorted(overlap)[:12]}")
    return files, {s: sorted(values) for s, values in ids.items()}


def reserved_ids(paths):
    ids = set()
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        values = record.get("layout_seeds", record.get("seeds"))
        if values is None and "first" in record and "count" in record:
            first, count, stride = int(record["first"]), int(record["count"]), int(record.get("seed_stride", 1))
            if count < 1 or stride < 1:
                raise ValueError(f"Invalid reserved layout seed range in {path}")
            values = range(first, first + count * stride, stride)
        if values is None:
            raise ValueError(f"Expected held-out layout IDs or a first/count/stride layout range: {path}")
        ids.update(int(seed) for seed in values)
    return ids


class Cache:
    def __init__(self, values, meta):
        self.inputs = Inputs(*(torch.from_numpy(np.concatenate(blocks)) for blocks in values))
        self.meta = {k: np.concatenate(blocks) for k, blocks in meta.items()}
        self.n = len(self.meta["seed"])

    def batch(self, ids, device):
        return Inputs(*(v[ids].to(device) for v in self.inputs))


def near(meta):
    t = meta["target"]
    return (np.linalg.norm(t[:, :2], axis=1) <= .03) & (np.abs(t[:, 2]) <= .02)


def cache(files, observer, size, split):
    values = [[], [], [], []]
    meta = {k: [] for k in ("target", "ready", "phase", "seed", "strength", "fingers", "red_green_contact",
                             "base_ready", "rp", "gp")}
    acquisition = Counter()
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            seed, strength, roll_in = int(f["scene_seed"]), float(f["strength"]), str(f["roll_in"].item())
            phase, tick, step = f["phase"], f["tick"], f["step"]
            acquisition[roll_in] += 1
            needed = np.isin(phase, (5, 6, 8))
            if not needed.any():
                continue
            if not np.all(np.diff(step.astype(np.int64)) > 0):
                raise ValueError(f"Expected strictly increasing, pre-command scene exposures in {path}")
            front, wrist, q = f["front"], f["wrist"], f["q"]
            target, ready = f["target"], f["ready"]
            fingers, contact = f["fingers"], f["red_green_contact"]
        n = len(phase)
        if (front.shape != (n, 3, 96, 128) or wrist.shape != front.shape or q.shape != (n, 6)
                or target.shape != (n, 3) or not np.isfinite(target).all() or not np.isin(ready, (0, 1)).all()):
            raise ValueError(f"Invalid supervised Stack alignment data in {path}")
        observer.reset()
        for start in range(0, n, size):
            rows = slice(start, start+size)
            inputs, records = observer.prepare_batch(front[rows].transpose(0, 2, 3, 1), wrist[rows].transpose(0, 2, 3, 1),
                q[rows], phase[rows], tick[rows], step[rows])
            selected = np.flatnonzero(needed[rows])
            if not len(selected):
                continue
            for blocks, feature in zip(values, inputs, strict=True):
                # A normal CPU tensor will be created from these observations before fitting the head.
                blocks.append(feature[torch.as_tensor(selected, device=feature.device)].cpu().numpy())
            idx = selected + start
            chunk = dict(target=target[idx], ready=ready[idx], phase=phase[idx], seed=np.full(len(idx), seed, np.int64),
                         strength=np.full(len(idx), strength, np.float32), fingers=fingers[idx],
                         red_green_contact=contact[idx], base_ready=[records[i].ready_prob for i in selected],
                         rp=[records[i].red_visible_prob for i in selected], gp=[records[i].green_visible_prob for i in selected])
            for k, v in chunk.items():
                meta[k].append(np.asarray(v))
    if not values[0]:
        raise ValueError(f"No alignment or lowering observations in the {split} roll-ins")
    data = Cache(values, meta)
    m = data.meta
    p6, good = m["phase"] == 6, m["ready"].astype(bool)
    receipt = {"attempted_scenes": len(files), "scenes_with_observations": len(np.unique(m["seed"])),
               "roll_in_scenes": dict(acquisition), "frames": data.n, "fine_ticks": int(p6.sum()),
               "post_placement_frames": int((m["phase"] == 8).sum()),
               "fine_near_frames": int((p6 & near(m)).sum()), "fine_ready_frames": int((p6 & good).sum()),
               "fine_ready_scenes": len(np.unique(m["seed"][p6 & good])),
               "fine_negative_near_scenes": len(np.unique(m["seed"][p6 & near(m) & ~good]))}
    print(json.dumps({"cached_split": split, **receipt}), flush=True)
    return data, receipt


def sampling(meta):
    fine, close, yes = meta["phase"] == 6, near(meta), meta["ready"].astype(bool)
    natural = scene_probabilities(meta, [(.8, fine), (.2, ~fine)])
    balanced = scene_probabilities(meta, [(.35, fine & yes), (.40, fine & close & ~yes),
                                          (.15, fine & ~close), (.10, ~fine)])
    proposal = .65 * natural + .35 * balanced
    return natural, proposal / proposal.sum()


def report(meta, estimate, probability):
    target = meta["target"]
    xy = 1000 * np.linalg.norm(estimate[:, :2] - target[:, :2], axis=1)
    gap = 1000 * np.abs(estimate[:, 2] - target[:, 2])
    fine, close = meta["phase"] == 6, near(meta)
    ready, seeds = meta["ready"].astype(bool), meta["seed"]
    groups = {}
    for name, mask in (("fine_near", fine & close), ("all_fine", fine), ("lowering", meta["phase"] == 5),
                       ("post_placement", meta["phase"] == 8),
                       ("strong_fine_near", fine & close & np.isclose(meta["strength"], 1.)),
                       ("both_wrist_confident", fine & close & (meta["rp"] >= .5) & (meta["gp"] >= .5)),
                       ("wrist_uncertain", fine & close & ((meta["rp"] < .5) | (meta["gp"] < .5))),
                       ("held_two_pads", fine & close & (meta["fingers"] == 2)),
                       ("ready_true", fine & ready), ("ready_false_near", fine & close & ~ready)):
        xy_stat = distance_summary(xy, seeds, mask)
        gap_stat = distance_summary(gap, seeds, mask)
        conf = visibility_summary(probability, ready, seeds, mask)
        scene_brier = None
        if mask.any():
            error = (probability - ready)**2
            scene_brier = float(np.mean([error[mask & (seeds == s)].mean() for s in np.unique(seeds[mask])]))
        groups[name] = {"xy_mm": xy_stat, "surface_gap_mm": gap_stat, "ready": conf,
                        "layout_balanced_brier": scene_brier}
    primary = groups["fine_near"]
    score = None
    conf = primary["ready"]
    if conf["tp"] + conf["fn"] and conf["tn"] + conf["fp"]:
        def q(key):
            stat = primary[key]
            return .5*(stat["seed_balanced_median_mm"] + stat["seed_balanced_p90_mm"])
        score = .45*q("xy_mm")/6 + .35*q("surface_gap_mm")/3 + .20*primary["layout_balanced_brier"]/.25
    return {"score": score, "groups": groups}


@torch.inference_mode()
def validate(model, data, size, device):
    model.eval()
    positions, p = [], []
    for start in range(0, data.n, size):
        xyz, logit = model(data.batch(slice(start, start+size), device))
        positions.append(xyz.cpu().numpy())
        p.append(logit.sigmoid().cpu().numpy())
    return report(data.meta, np.concatenate(positions), np.concatenate(p))


def epoch_fit(model, training, optimizer, rng, natural, draw, steps, size, device):
    model.train()
    total = torch.zeros(3, device=device)
    for _ in range(steps):
        rows = rng.choice(training.n, size, replace=True, p=draw)
        truth = torch.as_tensor(training.meta["target"][rows], dtype=torch.float32, device=device)
        ready = torch.as_tensor(training.meta["ready"][rows], dtype=torch.float32, device=device)
        estimate, logit = model(training.batch(rows, device))
        # Oversample near-target positives for geometric precision. Correct the
        # classification term back to the natural, layout-balanced deployment prior.
        weight = torch.as_tensor(natural[rows]/draw[rows], dtype=torch.float32, device=device)
        loss = torch.stack((F.smooth_l1_loss(estimate[:, :2]/.01, truth[:, :2]/.01, beta=.2),
                            F.smooth_l1_loss(estimate[:, 2]/.006, truth[:, 2]/.006, beta=.25),
                            (weight * F.binary_cross_entropy_with_logits(logit, ready, reduction="none")).mean()))
        optimizer.zero_grad(set_to_none=True)
        (loss[0] + loss[1] + .65*loss[2]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        total += loss.detach()
    return dict(zip(("xy_huber", "gap_huber", "readiness_bce"), (total/steps).tolist(), strict=True))


def save(path, model, sensor, seeds, epoch, score):
    payload = dict(format=FORMAT, schema=SCHEMA, network=model.state_dict(), split_seeds=seeds,
                   vision_sha256=sensor.checkpoint_sha256, bundle_sha256=sensor.bundle_sha256,
                   epoch=epoch, validation_score=score, selection=SELECTION)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run(args):
    if min(args.epochs, args.batch_size, args.encode_batch_size) < 1 or args.learning_rate <= 0:
        raise ValueError("Expected positive alignment fit settings")
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        raise ValueError("Expected at least one alignment update")
    root = args.root.resolve()
    out = (root/args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out/k).exists() for k in ("metrics.jsonl", "best.pt", "last.pt")):
        raise FileExistsError(f"Choose a fresh alignment-head output: {out}")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    sensor = MetricSensor(root, args.bundle, args.device)
    observer = StackAlignmentObserver(sensor)
    exclusions = reserved_ids([root/p for p in args.exclude_report])
    files, seeds = audit(root/args.data, sensor.split_seeds, exclusions)
    protocol = {"format": FORMAT, "schema": SCHEMA, "selection": SELECTION, "split_seeds": seeds,
                "vision_sha256": sensor.checkpoint_sha256, "bundle_sha256": sensor.bundle_sha256,
                "excluded_receipts": {str(p): digest(root/p) for p in args.exclude_report},
                "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate, "seed": args.seed}
    write_json(out/"protocol.json", protocol)
    inspected = {split: coverage(files[split], split) for split in ("training", "validation")}
    write_json(out/"data_coverage.json", inspected)
    if any(not part.get("fine_ready_scenes") or not part.get("fine_negative_near_scenes") for part in inspected.values()):
        raise ValueError("Need both geometrically ready and near-target not-ready fine ticks in each split. "
                         "Inspect data_coverage.json before continued acquisition.")
    started = monotonic()
    training, train_log = cache(files["training"], observer, args.encode_batch_size, "training")
    validation, val_log = cache(files["validation"], observer, args.encode_batch_size, "validation")
    baseline = report(validation.meta, validation.inputs.base.numpy(), validation.meta["base_ready"])
    write_json(out/"baseline_validation.json", baseline)
    if not train_log["fine_ready_scenes"] or not train_log["fine_negative_near_scenes"] or baseline["score"] is None:
        raise ValueError("Fine near-target geometry and readiness need both true-ready and not-ready oracle "
                         "frames on fresh training and validation scenes; see data_coverage.json")
    model = AlignmentHead().to(sensor.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.learning_rate/10)
    natural, proposal = sampling(training.meta)
    steps = args.steps_per_epoch or max(16, math.ceil(training.n / args.batch_size))
    best = None
    with (out/"metrics.jsonl").open("x",encoding="utf-8") as stream:
        for epoch in range(1, args.epochs+1):
            t = monotonic()
            loss = epoch_fit(model, training, optimizer, rng, natural, proposal, steps, args.batch_size, sensor.device)
            scheduler.step()
            measured = validate(model, validation, args.batch_size, sensor.device)
            score = measured["score"]
            row = {"epoch": epoch, "loss": loss, "seconds": monotonic()-t, **measured}
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            save(out/"last.pt", model, sensor, seeds, epoch, score)
            if score is not None and (best is None or score < best["score"]):
                best = {"epoch": epoch, "score": score}
                save(out/"best.pt", model, sensor, seeds, epoch, score)
                write_json(out/"best_validation.json", row)
            print(json.dumps({"epoch": epoch,"loss":loss,"score":score,"baseline":baseline["score"],
                              "fine_near":measured["groups"]["fine_near"]}), flush=True)
    summary = {"best":best,"baseline_score":baseline["score"],"beats_geometric_validation_baseline":bool(
        best is not None and best["score"] < baseline["score"]), "seconds":monotonic()-started,
        "training":train_log,"validation":val_log}
    write_json(out/"summary.json",summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exclude-report", type=Path, action="append", default=[],
                   help="Optional reserved-layout receipt with layout_seeds or seeds; metadata only")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--encode-batch-size", type=int, default=24)
    p.add_argument("--learning-rate", type=float, default=.0007)
    p.add_argument("--steps-per-epoch", type=int)
    p.add_argument("--seed", type=int, default=70261)
    print(json.dumps(run(p.parse_args()), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
