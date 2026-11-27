"""Read-only blind metric evaluation of frozen RGB sensors, with a matched wrist-image ablation."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.grasp_vision.train import Shard, distance_summary
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.workspace import PROJECT_ROOT, write_json
from .gripper_geometry import attachment_in_gripper
from .vision import ARM_COLORS, MetricSensor
from .vision_fit import read_scene, summarize_predictions, working_masks


def blind_inventory(root, forbidden):
    paths = sorted((root / "blind").glob("*.npz"))
    if not paths:
        raise ValueError(f"No complete blind scene shards in {root / 'blind'}")
    seen, shards, manifest = set(), [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            seeds = f["seed"]
            if (str(f["split"].item()) != "blind" or seeds.ndim != 1 or not len(seeds)
                    or seeds.dtype.kind not in "iu"):
                raise ValueError(f"Wrong split or invalid scene IDs in {path}")
        ids = set(int(s) for s in np.unique(seeds))
        if ids & (seen | forbidden):
            raise ValueError(f"Previously used or duplicate blind scenes in {path}: {sorted(ids & (seen | forbidden))}")
        seen.update(ids)
        shards.append(Shard(path, len(seeds), ids))
        manifest.append({"file": path.name, "rows": len(seeds), "sha256": digest(path)})
    return shards, manifest


def scene(shard, task):
    with np.load(shard.path, allow_pickle=False) as f:
        fmt = str(f["format"].item())
        steps, ticks, contacts = f["step"], f["phase_tick"], f["contacts"]
        success = np.broadcast_to(f["episode_success"], (shard.rows,)).copy()
        bottom = f["cube_bottom_m"] if "cube_bottom_m" in f else None
        if fmt == "lift_grasp_rgb_supervision_v1" and task == "lift":
            ph = f["phase"]
            data = dict(front=f["front"], wrist=f["wrist"][:, None], q=f["q"][:, None],
                        front_xy=f["front_xy"][:, None], wrist_rel=f["wrist_rel"][:, None, None],
                        front_visible=f["front_visible"][:, None], visible=f["visible"][:, None, None],
                        seed=f["seed"], strength=f["strength"], phase=ph,
                        planner_query=ph == -1, active_arm=np.where(ph >= 0, ARM_INDEX["right"], -1))
            contacts = contacts[:, None, None]
        else:
            data = None
    if data is None:
        data = read_scene(shard, task)
    ncolors = data["front_xy"].shape[1]
    data.update(step=steps, phase_tick=ticks, contacts=contacts, success=success,
                cube_bottom_m=np.full((shard.rows, ncolors), np.nan, np.float32) if bottom is None else bottom)
    return data


def batches(shards, task, size):
    blocks, filled = [], 0
    for shard in shards:
        values = scene(shard, task)
        pos = 0
        while pos < shard.rows:
            take = min(size - filled, shard.rows - pos)
            blocks.append({k: v[pos:pos + take] for k, v in values.items()})
            pos += take
            filled += take
            if filled == size:
                yield {k: np.concatenate([b[k] for b in blocks]) for k in values}
                blocks, filled = [], 0
    if blocks:
        yield {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def wrist_donors(meta, relevant, visible, rng):
    """Match stage, tick, arm, strength and object visibility across different physical layouts."""
    donor = np.full(len(visible), -1, dtype=np.int64)
    buckets = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(relevant):
        key = (int(meta["active_arm"][i]), int(meta["phase"][i]), int(meta["phase_tick"][i]),
               float(meta["strength"][i]), bool(visible[i]))
        buckets[key][int(meta["seed"][i])].append(i)
    for by_scene in buckets.values():
        if len(by_scene) < 2:
            continue
        seeds = rng.permutation(sorted(by_scene))
        for i, seed in enumerate(seeds):
            ours = by_scene[seed]
            other = by_scene[seeds[(i + 1) % len(seeds)]]
            donor[ours] = rng.choice(other, len(ours), replace=len(ours) > len(other))
    return donor


@torch.inference_mode()
def baseline(sensor, shards, batch_size):
    n = sum(s.rows for s in shards)
    data = SimpleNamespace(task=sensor.task, n=n, arms=sensor.arms, colors=sensor.colors, meta={})
    predicted, banks = {}, {}
    for color in sensor.colors:
        predicted["front", color] = (np.empty((n, 2), np.float32), None)
    for arm in sensor.arms:
        for color in ARM_COLORS[sensor.task][arm]:
            predicted[arm, color] = (np.empty((n, 3), np.float32), np.empty(n, np.float32))
    pos = 0
    for batch in batches(shards, sensor.task, batch_size):
        length = len(batch["seed"])
        rows = slice(pos, pos + length)
        for key, value in batch.items():
            if key in ("front", "wrist"):
                continue
            if key not in data.meta:
                data.meta[key] = np.empty((n, *value.shape[1:]), dtype=value.dtype)
            data.meta[key][rows] = value
        fronts = batch["front"].transpose(0, 2, 3, 1)
        front = sensor.front_encoded(sensor.encode_views(fronts), sensor.colors)
        for color, value in front.items():
            predicted["front", color][0][rows] = value.cpu().numpy()
        for a, arm in enumerate(sensor.arms):
            wrists = batch["wrist"][:, a].transpose(0, 2, 3, 1)
            features = sensor.encode_views(wrists)
            if arm not in banks:
                banks[arm] = type(features)(*(torch.empty((n, *v.shape[1:]), dtype=v.dtype) for v in features))
            for bank, value in zip(banks[arm], features, strict=True):
                bank[rows].copy_(value)
            wrist = sensor.wrist_encoded(features, batch["q"][:, a], arm)
            for color, (value, probability) in wrist.items():
                predicted[arm, color][0][rows] = value.cpu().numpy()
                predicted[arm, color][1][rows] = probability.cpu().numpy()
            if not pos:
                # Same input as rollout control, including resizing, image order, q and visibility.
                direct = sensor.measure_batch(fronts, wrists, batch["q"][:, a], arm)
                for c, (xy, rel, p) in direct.items():
                    np.testing.assert_allclose(xy, predicted["front", c][0][rows], rtol=1e-6, atol=1e-7)
                    np.testing.assert_allclose(rel, predicted[arm, c][0][rows], rtol=1e-6, atol=1e-7)
                    np.testing.assert_allclose(p, predicted[arm, c][1][rows], rtol=1e-6, atol=1e-7)
        pos += length
    return data, predicted, banks


@torch.inference_mode()
def wrist_shuffle(sensor, data, predicted, banks, size, shuffle_seed):
    rng, m = np.random.default_rng(shuffle_seed), data.meta
    result = {}
    for a, arm in enumerate(sensor.arms):
        for color in ARM_COLORS[sensor.task][arm]:
            c = sensor.colors.index(color)
            visible = m["visible"][:, a, c].astype(bool)
            pick, place, relevant = working_masks(data, arm, color)
            strong = np.isclose(m["strength"], 1.)
            donor = wrist_donors(m, (pick | place) & strong, visible, rng)
            eligible = np.flatnonzero(donor >= 0)
            swapped = np.full((data.n, 3), np.nan, np.float32)
            for start in range(0, len(eligible), size):
                rows = eligible[start:start + size]
                bank = banks[arm]
                features = type(bank)(*(x[donor[rows]].to(sensor.device) for x in bank))
                # Everything except the wrist RGB encoding stays at the recipient's frame.
                relative, _ = sensor.wrist_encoded(features, m["q"][rows, a], arm)[color]
                swapped[rows] = relative.cpu().numpy()
            target = m["wrist_rel"][:, a, c]
            matched_err = np.linalg.norm(predicted[arm, color][0] - target, axis=1) * 1000
            swapped_err = np.linalg.norm(swapped - target, axis=1) * 1000
            groups = {}
            for name, subset in (("local", relevant), ("local_visible", relevant & visible),
                                 ("pick_visible", pick & visible), ("place_visible", place & visible),
                                 ("local_hidden", relevant & ~visible)):
                scope = strong & subset
                chosen = scope & (donor >= 0)
                groups[name] = {"candidate_frames": int(scope.sum()),
                                "candidate_scenes": len(np.unique(m["seed"][scope])),
                                "matched_rgb": distance_summary(matched_err, m["seed"], chosen),
                                "swapped_rgb": distance_summary(swapped_err, m["seed"], chosen),
                                "mean_paired_change_mm": float(np.mean(swapped_err[chosen] - matched_err[chosen]))
                                                         if chosen.any() else None}
            pairs = np.stack((np.arange(data.n)[eligible], donor[eligible]), axis=1).astype("<i8")
            result[f"{arm}/{color}"] = {"pairs_sha256": sha256(pairs.tobytes()).hexdigest(), "groups": groups}
    return result


def stack_alignment(data, predictions):
    if data.task != "stack":
        return None
    m, a = data.meta, data.arms.index("right")
    red, green = data.colors.index("red"), data.colors.index("green")
    _, place, _ = working_masks(data, "right", "green")
    strong = np.isclose(m["strength"], 1.)
    selected = place & strong
    ids = np.flatnonzero(selected)
    if not len(ids):
        return {"frames": 0}
    r, rp = predictions["right", "red"]
    g, gp = predictions["right", "green"]
    fixed = m["wrist_rel"][:, a, red] - m["wrist_rel"][:, a, green]
    true_world_xy = m["front_xy"][:, red] - m["front_xy"][:, green]
    poses = np.stack([kinematics("right").gripper(q) for q in m["q"][ids, a]])
    rotation = poses[:, :3, :3]
    pred_xy = np.full((data.n, 2), np.nan)
    checked_xy = np.full_like(pred_xy, np.nan)
    pred_xy[ids] = np.einsum("nij,nj->ni", rotation, (r-g)[ids])[:, :2]
    checked_xy[ids] = np.einsum("nij,nj->ni", rotation, fixed[ids])[:, :2]
    xy_error = np.linalg.norm(pred_xy-true_world_xy, axis=1) * 1000
    fk_error = np.linalg.norm(checked_xy-true_world_xy, axis=1) * 1000
    rel_error = np.linalg.norm((r-g)-fixed, axis=1) * 1000
    two_visible = m["visible"][:, a, red].astype(bool) & m["visible"][:, a, green].astype(bool)
    two_pads = m["contacts"][:, a, red] == 2
    bottom = m["cube_bottom_m"][:, red]
    known_above = np.isfinite(bottom) & (bottom >= .05)
    # This is previous physical evidence along the same trajectory. It remains
    # separate from current contact and from episodes which simply ended well.
    carried_before = np.zeros(data.n, bool)
    for seed in np.unique(m["seed"][selected]):
        rows = np.flatnonzero(m["seed"] == seed)
        order = rows[np.argsort(m["step"][rows])]
        evidence = two_pads[order] & known_above[order] & np.isin(m["phase"][order], (3, 4))
        carried_before[order] = np.logical_or.accumulate(evidence)
    predicted_aligned = np.linalg.norm(pred_xy, axis=1) <= .006
    actually_aligned = np.linalg.norm(true_world_xy, axis=1) <= .006
    groups = {}
    for name, use in (("all", selected), ("both_visible", selected & two_visible),
                      ("both_predicted_visible", selected & (rp >= .5) & (gp >= .5)),
                      ("both_visible_two_pad_red_contact", selected & two_visible & two_pads),
                      ("both_visible_without_two_pad_red_contact", selected & two_visible & ~two_pads),
                      ("prior_clearance_and_current_two_pad_contact", selected & carried_before & two_pads),
                      ("successful_trajectories", selected & (m["success"] == 1))):
        groups[name] = {"horizontal_estimation_error_mm": distance_summary(xy_error, m["seed"], use),
                        "relative_vector_3d_error_mm": distance_summary(rel_error, m["seed"], use),
                        "fraction_of_estimates_within_6mm": float(np.mean(xy_error[use] <= 6)) if use.any() else None,
                        "alignment_at_6mm": {"tp": int((use & predicted_aligned & actually_aligned).sum()),
                             "fp": int((use & predicted_aligned & ~actually_aligned).sum()),
                             "fn": int((use & ~predicted_aligned & actually_aligned).sum()),
                             "tn": int((use & ~predicted_aligned & ~actually_aligned).sum())}}
    attachment = stack_attachment(data, predictions, ids, poses, selected, two_pads, carried_before)
    return {"frames": len(ids), "with_bottom_ground_truth": int((selected & np.isfinite(bottom)).sum()),
            "orientation_check_using_true_wrist_vector_mm": distance_summary(fk_error, m["seed"], selected),
            "definition": "World XY of R(q) @ (red wrist relative - green wrist relative), compared against "
                          "the simultaneous ground-truth difference of their world centers. Six mm is the "
                          "course XY tolerance. Contact and geometry alone do not certify course success.",
            "groups": groups, "red_attachment": attachment}


def stack_attachment(data, predictions, ids, poses, selected, two_pads, carried_before):
    m, a = data.meta, data.arms.index("right")
    red, green = data.colors.index("red"), data.colors.index("green")
    red_xyz, red_prob = predictions["right", "red"]
    jaw = m["q"][:, a, 5]
    observed = attachment_in_gripper(red_xyz, jaw)
    actual = attachment_in_gripper(m["wrist_rel"][:, a, red], jaw)
    anchor = np.full(data.n, -1, dtype=np.int64)
    for scene_id in np.unique(m["seed"][selected]):
        rows = np.flatnonzero(m["seed"] == scene_id)
        last = -1
        for row in rows[np.argsort(m["step"][rows])]:
            # A deployed policy knows its phase and confidence at this instant.
            # No ground-truth visibility, contact, height or future frame selects an anchor.
            if m["phase"][row] in (3, 4) and red_prob[row] >= .5:
                last = row
            if selected[row]:
                anchor[row] = last
    has = selected & (anchor >= 0)
    anchor_ids = np.flatnonzero(has)
    direct = np.linalg.norm(observed - actual, axis=1) * 1000
    frozen = np.full(data.n, np.nan)
    slip = np.full(data.n, np.nan)
    frozen[has] = np.linalg.norm(observed[anchor[has]] - actual[has], axis=1) * 1000
    slip[has] = np.linalg.norm(actual[anchor[has]] - actual[has], axis=1) * 1000
    # Check the complete URDF origin and joint axis conventions against the simultaneous
    # simulator world XY labels, then use exactly that transform on the visual prediction.
    oracle_world = np.einsum("nij,nj->ni", poses[:, :3, :3], actual[ids]) + poses[:, :3, 3]
    calibration = np.full(data.n, np.nan)
    calibration[ids] = np.linalg.norm(oracle_world[:, :2] - m["front_xy"][ids, red], axis=1) * 1000
    xy_delta_error = np.full(data.n, np.nan)
    current_poses = poses[np.searchsorted(ids, anchor_ids)]
    cube = np.einsum("nij,nj->ni", current_poses[:, :3, :3], observed[anchor[has]]) + current_poses[:, :3, 3]
    green_xy = predictions["front", "green"][0][has]
    target_delta = m["front_xy"][has, red] - m["front_xy"][has, green]
    xy_delta_error[has] = np.linalg.norm(cube[:, :2] - green_xy - target_delta, axis=1) * 1000
    wrist_visible = m["visible"][:, a, red].astype(bool)
    front_green = m["front_visible"][:, green].astype(bool)
    groups = {}
    for name, scope in (("all", selected), ("bilateral_red_now", selected & two_pads),
                        ("bilateral_red_now_and_prior_clearance", selected & two_pads & carried_before),
                        ("red_wrist_hidden_green_front_visible", selected & ~wrist_visible & front_green),
                        ("held_red_wrist_hidden_green_front_visible", selected & two_pads & ~wrist_visible & front_green),
                        ("release_bilateral_red_now", selected & (m["phase"] == 6) & two_pads)):
        chosen = scope & has
        groups[name] = {"candidate_frames": int(scope.sum()), "anchor_coverage_frames": int(chosen.sum()),
                        "current_wrist_3d_mm": distance_summary(direct, m["seed"], chosen),
                        "frozen_visual_attachment_3d_mm": distance_summary(frozen, m["seed"], chosen),
                        "actual_offset_change_since_anchor_mm": distance_summary(slip, m["seed"], chosen),
                        "frozen_red_and_front_green_xy_error_mm": distance_summary(xy_delta_error, m["seed"], chosen)}
    return {"anchor": "Last sampled phase 3/4 observation with predicted red wrist visibility >=0.5, "
                      "before the current placement tick. Position in rigid gripper coordinates includes "
                      "the two-pad midpoint computed from the measured jaw angle.",
            "world_xy_check_using_true_wrist_and_urdf_mm": distance_summary(calibration, m["seed"], selected),
            "groups": groups}


def run(args):
    if args.batch_size < 1:
        raise ValueError("Need a positive evaluation batch size")
    root, output = args.root.resolve(), (args.root / args.output).resolve()
    if output.exists() and any((output / name).exists() for name in ("protocol.json", "blind_errors.json", "wrist_shuffle.json")):
        raise FileExistsError(f"Choose a fresh frozen visual evaluation directory: {output}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sensor = MetricSensor(root, args.bundle, args.device)
    forbidden = set(sensor.split_seeds["training"]) | set(sensor.split_seeds["validation"])
    shards, manifest = blind_inventory(root / args.data, forbidden)
    output.mkdir(parents=True, exist_ok=True)
    layout_seeds = sorted(s for shard in shards for s in shard.seeds)
    protocol = {"task": sensor.task, "split": "blind", "layout_seeds": layout_seeds, "shards": manifest,
                "bundle_sha256": sensor.bundle_sha256, "checkpoint_sha256": sensor.checkpoint_sha256,
                "outline_sha256": sensor.outline_sha256, "disjoint_from_fit_layouts": len(forbidden),
                "shuffle_seed": args.shuffle_seed, "shuffle_matching": ["different_layout", "active_arm",
                    "same_phase", "same_phase_tick", "same_strength", "same_actual_visibility_for_object"]}
    write_json(output / "protocol.json", protocol)
    data, predictions, banks = baseline(sensor, shards, args.batch_size)
    errors = summarize_predictions(data, predictions)
    errors["frozen_score_mm"] = errors.pop("selection_score_mm")
    for name, item in errors["primary"].items():
        if "visibility" in item:
            counts = item["visibility"]
            n = counts["frames"]
            counts["actual_visible_rate"] = (counts["tp"] + counts["fn"]) / n if n else None
            counts["predicted_visible_rate"] = (counts["tp"] + counts["fp"]) / n if n else None
    errors["strong_stack_placement"] = stack_alignment(data, predictions)
    write_json(output / "blind_errors.json", errors)
    shuffled = wrist_shuffle(sensor, data, predictions, banks, args.batch_size, args.shuffle_seed)
    write_json(output / "wrist_shuffle.json", shuffled)
    return {"task": sensor.task, "frames": data.n, "scenes": len(layout_seeds), "primary": errors["primary"],
            "strong_stack_placement": errors["strong_stack_placement"], "wrist_shuffle": shuffled}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--shuffle-seed", type=int, default=87521)
    print(json.dumps(run(p.parse_args()), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
