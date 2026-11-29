"""Fit selective front XY and evidence heads, calibrated on independent validation scenes."""
import argparse
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.policy.contract import IMAGE_HW
from embodied_project.policy.recurrent import select_device
from embodied_project.training.vision.fit_lift import Shard, distance_summary, scene_probabilities
from embodied_project.workspace import PROJECT_ROOT, write_json
from embodied_project.perception.front_calibration import (
    FEATURES, LABEL_RULE, POSITION_FEATURES, THRESHOLD_RULE, FrontHeads, _source, evidence, front_features, save_artifact,
)
from embodied_project.perception.wrist.sensor import MetricSensor


SELECTION = ("Mean by color of (scene-balanced median + P90) / 2 across all clear XY labels, in mm, "
             "+ one cube width in mm times the scene-balanced fraction of clear evidence rejected.")
MIN_QUERY_SCENES = 10
POSITION_RULE = {"split": "validation", "minimum_query_scenes": MIN_QUERY_SCENES, "tie": "old",
                 "criterion": "Keep fine only when its all-clear scene-balanced mean of P50/P90 strictly improves "
                              "and its scene-balanced clear planner-query P90 does not increase. Protect accepted "
                              "clear planner queries too when supported. If the planner query cohort has fewer "
                              "than 10 scenes, protect the all-clear P90 instead. Both heads share one acceptance mask."}
PUBLICATION_RULE = ("For every color require both hidden and clear evidence in training and independent validation, "
                    "zero validation hidden accepts, the calibrated cap on partial accepts when present, and at "
                    "least one accepted validation clear observation.")


def inventory(roots, inherited):
    shards = {s: [] for s in ("training", "validation", "blind")}
    seeds = {s: set() for s in shards}
    for root in roots:
        for split in shards:
            for path in sorted((root / split).glob("*.npz")):
                if split == "blind":
                    # The collectors publish one scene per canonical filename. No blind
                    # archive is opened, even to obtain its identity.
                    match = re.fullmatch(r"scene-([0-9]+)", path.stem)
                    if match is None:
                        raise ValueError(f"Blind split needs the collector's scene-<seed>.npz filenames: {path}")
                    scene = {int(match[1])}
                    if scene & seeds[split]:
                        raise ValueError(f"Repeated blind scene across data roots: {path}")
                    seeds[split].update(scene)
                    shards[split].append(Shard(path, 0, scene))
                    continue
                with np.load(path, allow_pickle=False) as f:
                    ids = f["seed"]
                if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu":
                    raise ValueError(f"Invalid scene identities at {path}")
                scene = set(map(int, np.unique(ids)))
                if scene & seeds[split]:
                    raise ValueError(f"Repeated {split} scenes across input shards at {path}")
                seeds[split].update(scene)
                shards[split].append(Shard(path, len(ids), scene))
    if not all(shards[s] for s in ("training", "validation")):
        raise ValueError("Both training and validation need scene shards")
    combined = {s: seeds[s] | set(inherited.get(s, [])) for s in seeds}
    for left, right in (("training", "validation"), ("training", "blind"), ("validation", "blind")):
        overlap = combined[left] & combined[right]
        if overlap:
            raise ValueError(f"Visual parent or direct scene leakage across {left}/{right}: {sorted(overlap)[:6]}")
    return shards, {s: sorted(seeds[s]) for s in ("training", "validation")}, {
        s: sorted(combined[s]) for s in ("training", "validation")}


def read_scene(shard, task, colors):
    with np.load(shard.path, allow_pickle=False) as f:
        fmt = str(f["format"].item())
        d = {k: f[k] for k in ("front", "front_xy", "front_visible", "seed", "strength", "phase")}
        if fmt == "lift_grasp_rgb_supervision_v1" and task == "lift":
            d["front_xy"], d["front_visible"] = d["front_xy"][:, None, :], d["front_visible"][:, None]
            d["area"] = f["front_red_area_px"][:, None]
        elif fmt == "metric_contact_rgb_supervision_v1" and str(f["task"].item()) == task:
            if tuple(f["colors"].tolist()) != tuple(colors):
                raise ValueError(f"Wrong front color order in {shard.path}")
            d["area"] = f["front_area_px"]
        else:
            raise ValueError(f"Unsupported supervision for {task} in {shard.path}")
        d["query"] = f["planner_query"] if "planner_query" in f else d["phase"] == -1
    n, c = shard.rows, len(colors)
    if d["front"].shape != (n, 3, *IMAGE_HW) or d["front"].dtype != np.uint8:
        raise ValueError(f"Invalid front RGB at {shard.path}")
    if d["front_xy"].shape != (n, c, 2) or d["area"].shape != (n, c) or d["front_visible"].shape != (n, c):
        raise ValueError(f"Invalid front target geometry at {shard.path}")
    if (set(map(int, np.unique(d["seed"]))) != shard.seeds or not np.isfinite(d["front_xy"]).all()
            or any(d[k].shape != (n,) for k in ("seed", "strength", "phase", "query"))):
        raise ValueError(f"Invalid front metadata at {shard.path}")
    d["hidden"], d["partial"], d["clear"] = evidence(d.pop("front_visible"), d["area"])
    return d


def batches(shards, task, colors, size):
    blocks, filled = [], 0
    for shard in shards:
        d = read_scene(shard, task, colors)
        start = 0
        while start < shard.rows:
            count = min(size-filled, shard.rows-start)
            blocks.append({k: v[start:start+count] for k, v in d.items()})
            filled += count
            start += count
            if filled == size:
                yield {k: np.concatenate([b[k] for b in blocks]) for k in d}
                filled, blocks = 0, []
    if blocks:
        yield {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


@torch.inference_mode()
def cache(base, shards, size):
    rows = sum(s.rows for s in shards)
    meta = {"features": torch.empty((rows, len(base.colors), FEATURES), dtype=torch.float32)}
    start = 0
    for batch in batches(shards, base.task, base.colors, size):
        ids = slice(start, start+len(batch["seed"]))
        features = base.model.encode_rgb(torch.from_numpy(batch.pop("front")).to(base.device))
        meta["features"][ids].copy_(front_features(base, features, base.colors))
        for key, value in batch.items():
            if key not in meta:
                meta[key] = np.empty((rows, *value.shape[1:]), dtype=value.dtype)
            meta[key][ids] = value
        start = ids.stop
    return meta


def masked_loss(xy, logits, truth, clear):
    """Only sufficiently visible rows produce a location gradient, including mixed minibatches."""
    loss = F.binary_cross_entropy_with_logits(logits, clear.to(logits.dtype))
    if clear.any():
        loss = loss + F.smooth_l1_loss(xy[clear]/.03, truth[clear]/.03, beta=.005/.03)
    return loss


def scene_rate(seed, selected, accepted):
    if not selected.any():
        return None
    _, ids, counts = np.unique(seed[selected], return_inverse=True, return_counts=True)
    return float(np.mean(np.bincount(ids, weights=accepted[selected].astype(float))/counts))


def calibrate(prob, seed, hidden, partial, clear):
    """Lowest eligible threshold. Tied scores are accepted or rejected together in deployment."""
    p = np.asarray(prob, dtype=np.float32)
    if not np.isfinite(p).all() or not ((p >= 0.) & (p <= 1.)).all():
        raise ValueError("Invalid validation evidence scores")
    above = lambda x: float(np.nextafter(np.float32(x), np.float32(np.inf)))
    if not hidden.any() or not clear.any():
        return above(1.)
    threshold = max(THRESHOLD_RULE["minimum_probability"], above(p[hidden].max()))
    if partial.any():
        _, idx, count = np.unique(seed[partial], return_inverse=True, return_counts=True)
        weights = 1./(len(count)*count[idx])
        levels, bins = np.unique(p[partial], return_inverse=True)
        mass = np.cumsum(np.bincount(bins, weights=weights)[::-1])
        too_many = np.flatnonzero(mass > THRESHOLD_RULE["max_scene_balanced_partial_accept_rate"] + 1e-12)
        if len(too_many):
            threshold = max(threshold, above(levels[::-1][too_many[0]]))
    return threshold


def publication_evidence(counts, validation):
    issues, unmeasured = [], []
    for color, measured in validation.items():
        for split in ("training", "validation"):
            group = counts[split][color]
            for label, description in (("hidden", "fully occluded, with zero visible pixel area"),
                                       ("clear", "visibly exposed with at least 8 input pixels of area")):
                if group[label] == 0:
                    issues.append(dict(color=color, split=split, code=f"missing_{label}",
                                       action=f"Collect independent {split} scenes with {color} {description}."))
            if not group["partial"]:
                unmeasured.append(dict(color=color, split=split, group="partial"))
        clear, hidden, partial = (measured[k] for k in ("clear", "hidden", "partial"))
        if clear["frames"] and clear["accepted"] == 0:
            issues.append(dict(color=color, split="validation", code="all_clear_rejected",
                               action="Inspect clear/occluded score overlap and fit on additional labeled exposures."))
        if hidden["accepted"]:
            issues.append(dict(color=color, split="validation", code="hidden_accepted",
                               action="Recalibrate on completely occluded validation examples."))
        if (partial["scene_accept_rate"] is not None and
                partial["scene_accept_rate"] > THRESHOLD_RULE["max_scene_balanced_partial_accept_rate"] + 1e-12):
            issues.append(dict(color=color, split="validation", code="partial_accept_rate_above_limit",
                               action="Recalibrate on partially exposed validation examples."))
    return dict(eligible=not issues, issues=issues, unmeasured=unmeasured, rule=PUBLICATION_RULE)


@torch.inference_mode()
def validate(heads, data, colors, batch_size, device):
    report, thresholds, scores = {}, {}, []
    for i, color in enumerate(colors):
        predicted, probs = [], []
        for start in range(0, len(data["seed"]), batch_size):
            x = data["features"][start:start+batch_size, i].to(device)
            xy, logits = heads.heads[color](x)
            predicted.append(xy.cpu().numpy())
            probs.append(logits.sigmoid().cpu().numpy())
        p = np.concatenate(probs)
        err = 1000*np.linalg.norm(np.concatenate(predicted)-data["front_xy"][:, i], axis=1)
        hidden, partial, clear = (data[k][:, i] for k in ("hidden", "partial", "clear"))
        seed = data["seed"]
        t = thresholds[color] = calibrate(p, seed, hidden, partial, clear)
        accepted = p >= t
        def metrics(mask):
            return dict(frames=int(mask.sum()), accepted=int((mask & accepted).sum()),
                        scene_accept_rate=scene_rate(seed, mask, accepted))
        xy = distance_summary(err, seed, clear)
        report[color] = dict(threshold=t, hidden=metrics(hidden), partial=metrics(partial), clear=metrics(clear),
                             clear_xy=xy, accepted_clear_xy=distance_summary(err, seed, accepted & clear),
                             clear_initial_xy=distance_summary(err, seed, clear & (data["phase"] == -1)),
                             clear_strong_xy=distance_summary(err, seed, clear & np.isclose(data["strength"], 1.)))
        if clear.any():
            scores.append(.5*(xy["seed_balanced_median_mm"]+xy["seed_balanced_p90_mm"]) +
                          2000*CUBE_HALF_SIZE_M*(1.-report[color]["clear"]["scene_accept_rate"]))
    score = float(np.mean(scores)) if len(scores) == len(colors) else None
    return report, thresholds, score


def compare_positions(old_error, fine_error, seed, clear, query, accepted, mode):
    """Compare paired errors in millimetres, protecting the planner's high-error tail."""
    masks = {"clear": clear, "accepted_clear": clear & accepted,
             "clear_planner_query": clear & query, "accepted_clear_planner_query": clear & query & accepted}
    summaries = {name: {group: distance_summary(errors, seed, mask) for group, mask in masks.items()}
                 for name, errors in (("old", old_error), ("fine", fine_error))}
    old, fine = summaries["old"], summaries["fine"]
    query_reliable = old["clear_planner_query"]["scenes"] >= MIN_QUERY_SCENES
    protected = ["clear_planner_query"] if query_reliable else ["clear"]
    if old["accepted_clear_planner_query"]["scenes"] >= MIN_QUERY_SCENES:
        protected.append("accepted_clear_planner_query")
    chosen, reason = "old", "no clear validation frames"
    if mode == "fine":
        chosen, reason = "fine", "fine was explicitly requested"
    elif old["clear"]["frames"]:
        regression = [group for group in protected if
                      fine[group]["seed_balanced_p90_mm"] > old[group]["seed_balanced_p90_mm"]]
        def broad_score(summary):
            return .5*(summary["clear"]["seed_balanced_median_mm"] + summary["clear"]["seed_balanced_p90_mm"])
        if regression:
            reason = "higher P90 in " + ", ".join(regression)
        elif broad_score(fine) < broad_score(old):
            chosen, reason = "fine", "improved all-clear position score with protected P90s"
        else:
            reason = "no improvement in the all-clear position score"
    return dict(chosen=chosen, reason=reason, protected_cohorts=protected,
                query_fallback=None if query_reliable else f"fewer than {MIN_QUERY_SCENES} independent query layouts",
                old=old, fine=fine, chosen_metrics=summaries[chosen])


@torch.inference_mode()
def publish_positions(heads, base, val, thresholds, batch_size, mode):
    """Compose a release from the best visibility epoch, replacing only selected position parameters."""
    if mode not in ("validation", "fine"):
        raise ValueError("Unknown position selection mode")
    report = dict(mode=mode, rule=POSITION_RULE, colors={})
    query = val["query"].astype(bool) | (val["phase"] == -1)
    for i, color in enumerate(base.colors):
        source, center, scale = _source(base, color)
        head = heads.heads[color]
        old_xy, fine_xy, probabilities = [], [], []
        for x in val["features"][:, i].split(batch_size):
            x = x.to(base.device)
            old_xy.append((center + scale*source.readout(x[:, :POSITION_FEATURES])).cpu().numpy())
            xy, logits = head(x)
            fine_xy.append(xy.cpu().numpy())
            probabilities.append(logits.sigmoid().cpu().numpy())
        truth = val["front_xy"][:, i]
        old_error = 1000*np.linalg.norm(np.concatenate(old_xy)-truth, axis=1)
        fine_error = 1000*np.linalg.norm(np.concatenate(fine_xy)-truth, axis=1)
        accepted = np.concatenate(probabilities) >= thresholds[color]
        comparison = compare_positions(old_error, fine_error, val["seed"], val["clear"][:, i], query, accepted, mode)
        comparison["threshold"] = thresholds[color]
        report["colors"][color] = comparison
        if comparison["chosen"] == "old":
            head.position.load_state_dict(source.readout.state_dict())
            head.center.copy_(center)
            head.scale.copy_(scale)
    return report


def run(args):
    if min(args.epochs, args.batch_size, args.encode_batch_size) < 1 or (
            args.steps_per_epoch is not None and args.steps_per_epoch < 1) or min(args.xy_lr, args.visibility_lr) <= 0:
        raise ValueError("Use positive fit settings")
    root, started = args.root.resolve(), monotonic()
    output = (root / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ("best.pt", "last.pt", "metrics.jsonl", "best_validation.json", "summary.json")):
        raise FileExistsError(f"Choose a fresh front fit destination: {output}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = select_device(args.device)
    base = MetricSensor(root, args.base_bundle, device=str(device))
    shards, direct, lineage = inventory([root/p for p in args.data], base.split_seeds)
    write_json(output/"split_seeds.json", lineage)
    write_json(output/"config.json", dict(task=base.task, data=list(map(str, args.data)),
        base_bundle=str(args.base_bundle), base_bundle_sha256=base.bundle_sha256, label_rule=LABEL_RULE,
        threshold_rule=THRESHOLD_RULE, selection=SELECTION, position_selection=args.position_selection,
        position_rule=POSITION_RULE, publication_rule=PUBLICATION_RULE, seed=args.seed, epochs=args.epochs,
        batch_size=args.batch_size, encode_batch_size=args.encode_batch_size, steps_per_epoch=args.steps_per_epoch,
        visibility_lr=args.visibility_lr, xy_lr=args.xy_lr))
    train, val = (cache(base, shards[s], args.encode_batch_size) for s in ("training", "validation"))
    heads = FrontHeads(base).to(device)
    optimizer = torch.optim.AdamW([{"params": [p for h in heads.heads.values() for p in h.position.parameters()],
                                    "lr": args.xy_lr},
                                   {"params": [p for h in heads.heads.values() for p in h.visibility.parameters()],
                                    "lr": args.visibility_lr}], weight_decay=1e-4)
    sampling = []
    for i in range(len(base.colors)):
        clear = train["clear"][:, i]
        if not clear.any():
            heads.heads[base.colors[i]].position.requires_grad_(False)
        query = train["query"].astype(bool) | (train["phase"] == -1)
        sampling.append(scene_probabilities(train, [(.25, train["hidden"][:, i]), (.25, train["partial"][:, i]),
                                                     (.25, clear & query), (.25, clear & ~query)]))
    steps = args.steps_per_epoch or min(300, max(40, int(np.ceil(len(train["seed"])/args.batch_size))))
    counts = {s: {c: {k: int(d[k][:, i].sum()) for k in ("hidden", "partial", "clear")}
                       for i, c in enumerate(base.colors)} for s, d in (("training", train), ("validation", val))}
    scenes = {s: {c: {k: len(np.unique(d["seed"][d[k][:, i]])) for k in ("hidden", "partial", "clear")}
                       for i, c in enumerate(base.colors)} for s, d in (("training", train), ("validation", val))}
    print(json.dumps(dict(task=base.task, cache_seconds=monotonic()-started, evidence=counts, steps=steps)), flush=True)
    best = best_state = best_row = best_thresholds = None
    eligible_epochs = 0
    with (output/"metrics.jsonl").open("x", encoding="utf8") as log:
        for epoch in range(1, args.epochs+1):
            heads.train()
            total = torch.zeros((), device=device)
            for _ in range(steps):
                losses = []
                for i, color in enumerate(base.colors):
                    ids = rng.choice(len(train["seed"]), args.batch_size, p=sampling[i])
                    xy, logits = heads.heads[color](train["features"][ids, i].to(device))
                    truth = torch.as_tensor(train["front_xy"][ids, i], dtype=torch.float32, device=device)
                    mask = torch.as_tensor(train["clear"][ids, i], device=device)
                    losses.append(masked_loss(xy, logits, truth, mask))
                loss = torch.stack(losses).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(heads.parameters(), 5.)
                optimizer.step()
                total += loss.detach()
            metrics, thresholds, score = validate(heads.eval(), val, base.colors, args.batch_size, device)
            publication = publication_evidence(counts, metrics)
            row = dict(epoch=epoch, seconds=monotonic()-started, loss=float(total.item()/steps), score_mm=score,
                       validation=metrics, publication=publication)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(json.dumps(row, allow_nan=False), flush=True)
            save = dict(thresholds=thresholds, split_seeds=lineage, direct_split_seeds=direct, epoch=epoch, selection=SELECTION)
            save_artifact(output/"last.pt", heads, base, **save, checkpoint_role="diagnostic", publication=publication)
            if score is not None and publication["eligible"]:
                eligible_epochs += 1
            if score is not None and publication["eligible"] and (best is None or score < best["score_mm"]):
                best = dict(epoch=epoch, score_mm=score)
                best_state = {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()}
                best_row, best_thresholds = row, thresholds
    if best is not None:
        heads.load_state_dict(best_state)
        selection = publish_positions(heads.eval(), base, val, best_thresholds, args.batch_size, args.position_selection)
        published_metrics, published_thresholds, published_score = validate(heads, val, base.colors, args.batch_size, device)
        if published_thresholds != best_thresholds:
            raise RuntimeError("Position composition changed the visibility gate")
        publication = publication_evidence(counts, published_metrics)
        fine_score = best["score_mm"]
        best = dict(epoch=best["epoch"], fine_epoch_score_mm=fine_score, score_mm=published_score,
                    position_sources={c: v["chosen"] for c, v in selection["colors"].items()})
        write_json(output/"best_validation.json", dict(best_row, fine_epoch_score_mm=fine_score,
                   score_mm=published_score, validation=published_metrics, position_selection=selection))
        save_artifact(output/"best.pt", heads, base, thresholds=published_thresholds, split_seeds=lineage,
                      direct_split_seeds=direct, epoch=best["epoch"], selection=SELECTION, position_selection=selection,
                      checkpoint_role="release", publication=publication)
    result = dict(status="released" if best is not None else "diagnostic_only",
                  release_artifact="best.pt" if best is not None else None, diagnostic_artifact="last.pt", best=best,
                  eligible_epochs=eligible_epochs, publication=publication, evidence=counts, evidence_scenes=scenes,
                  seconds=monotonic()-started)
    write_json(output/"summary.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--base-bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--encode-batch-size", type=int, default=48)
    p.add_argument("--visibility-lr", type=float, default=.001)
    p.add_argument("--xy-lr", type=float, default=.0002)
    p.add_argument("--position-selection", choices=("validation", "fine"), default="validation",
                   help="Per color, protect published planner-query accuracy or explicitly publish the fitted XY.")
    p.add_argument("--seed", type=int, default=37627)
    print(json.dumps(run(p.parse_args()), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
