"""Blind metric pose errors and paired frozen Lift control with an initial front-XY substitution."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path

import cv2
import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.neural_contact.sampler import EpisodeSampler
from embodied_project.workspace import PROJECT_ROOT, write_json
from .estimator import FrontPredictor, FrontXYEstimator
from .model import load_model


STRENGTHS = (0., .55, 1.)
PRIMARY_PHASES = (-1, 1, 2)


def fitted_seeds(checkpoint):
    record = torch.load(checkpoint, map_location="cpu", weights_only=True)
    groups = record["split_seeds"]
    train, validation = (set(map(int, groups[k])) for k in ("training", "validation"))
    if not train or not validation or train & validation:
        raise ValueError("The frozen visual model must declare disjoint training and validation layouts")
    return train | validation


def _error_groups(errors, seeds, phases, strengths, visible):
    """Frame-weighted Euclidean error. Retain the number of independent layouts in every cell."""
    records = []
    for strength in (None, *sorted(set(strengths.tolist()))):
        by_strength = np.ones(len(errors), bool) if strength is None else strengths == strength
        for phase in (None, *sorted(set(phases.tolist()) | set(PRIMARY_PHASES))):
            by_phase = by_strength if phase is None else by_strength & (phases == phase)
            for value in (None, True, False):
                mask = by_phase if value is None else by_phase & (visible == value)
                sample = errors[mask]
                records.append(dict(strength=STRENGTHS[strength] if strength is not None else None,
                    phase=phase, visible=value, frames=int(mask.sum()), layouts=len(np.unique(seeds[mask])),
                    median_mm=float(np.median(sample)) if len(sample) else None,
                    p90_mm=float(np.quantile(sample, .9)) if len(sample) else None))
    return records


def wrist_mask_border(packed, visible):
    height, width = IMAGE_HW
    if packed.dtype != np.uint8 or packed.shape != (len(visible), height, (width+7)//8):
        raise ValueError("Invalid packed wrist foreground mask")
    mask = np.unpackbits(packed, axis=-1, count=width)
    if not np.array_equal(mask.any(axis=(1, 2)), visible):
        raise ValueError("Wrist visibility and red foreground mask disagree")
    return mask[:, 0, :].any(1) | mask[:, -1, :].any(1) | mask[:, :, 0].any(1) | mask[:, :, -1].any(1)


def wrist_contact_border_errors(errors, seeds, phases, strengths, visible, border):
    records = []
    for strength in (None, *sorted(set(strengths.tolist()))):
        by_strength = np.ones(len(errors), bool) if strength is None else strengths == strength
        for phase in (None, 1, 2):
            contact_phase = np.isin(phases, (1, 2)) if phase is None else phases == phase
            for at_edge in (True, False):
                mask = visible & contact_phase & by_strength & (border == at_edge)
                sample = errors[mask]
                records.append(dict(strength=STRENGTHS[strength] if strength is not None else None,
                    phases=[1, 2] if phase is None else [phase], touches_image_edge=at_edge,
                    frames=int(mask.sum()), layouts=len(np.unique(seeds[mask])),
                    median_mm=float(np.median(sample)) if len(sample) else None,
                    p90_mm=float(np.quantile(sample, .9)) if len(sample) else None))
    return records


@torch.inference_mode()
def blind_errors(network, data, excluded, device, *, batch_size=128):
    folder = data if data.name == "blind" else data / "blind"
    paths = sorted(folder.glob("*.npz"))
    if not paths:
        raise ValueError(f"No blind RGB shards in {folder}")
    records, shards, seen = [], [], set()
    split_hash = sha256()
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            seeds = shard["seed"]
            if seeds.ndim != 1 or not len(seeds) or not np.issubdtype(seeds.dtype, np.integer):
                raise ValueError(f"Invalid scene layout IDs in {path}")
            layout = int(seeds[0])
            if np.any(seeds != layout) or layout in seen or layout in excluded:
                raise ValueError(f"Repeated, mixed or previously fitted visual layout {layout} in {path}")
            seen.add(layout)
            n = len(seeds)
            front, wrist, q = (shard[k] for k in ("front", "wrist", "q"))
            front_xy, wrist_rel = shard["front_xy"], shard["wrist_rel"]
            fvis, wvis, phase, raw_strength = (shard[k] for k in ("front_visible", "visible", "phase", "strength"))
            if (front.shape != (n, 3, *IMAGE_HW) or wrist.shape != front.shape or front.dtype != np.uint8
                    or wrist.dtype != np.uint8 or q.shape != (n, 6) or front_xy.shape != (n, 2)
                    or wrist_rel.shape != (n, 3) or any(a.shape != (n,) for a in (fvis, wvis, phase, raw_strength))
                    or not np.issubdtype(phase.dtype, np.integer) or not np.isin(fvis, (0, 1)).all()
                    or not np.isin(wvis, (0, 1)).all() or not all(np.isfinite(a).all() for a in (q, front_xy, wrist_rel))):
                raise ValueError(f"Invalid blind RGB, metric targets or stratification fields in {path}")
            levels = np.isclose(raw_strength[:, None], STRENGTHS, atol=1e-5, rtol=0)
            if not np.all(levels.sum(1) == 1):
                raise ValueError(f"Unexpected randomization strength in {path}")
            border = wrist_mask_border(shard["wrist_mask_bits"], wvis.astype(bool))
            front_errors, wrist_errors, probabilities = [], [], []
            for start in range(0, n, batch_size):
                i = slice(start, start + batch_size)
                f = torch.as_tensor(front[i], device=device)
                w = torch.as_tensor(wrist[i], device=device)
                joints = torch.as_tensor(q[i], dtype=torch.float32, device=device)
                front_prediction, wrist_prediction, probability = network.predict(f, w, joints)
                if not records and start == 0:
                    torch.testing.assert_close(front_prediction, network.predict_front(f), rtol=1e-6, atol=1e-7)
                xy = front_prediction.cpu().numpy()
                relative = wrist_prediction.cpu().numpy()
                probability = probability.cpu().numpy()
                if (xy.shape != front_xy[i].shape or relative.shape != wrist_rel[i].shape
                        or probability.shape != (len(xy),) or not np.isfinite(probability).all()
                        or np.any((probability < 0) | (probability > 1))
                        or not np.isfinite(xy).all() or not np.isfinite(relative).all()):
                    raise ValueError(f"Invalid frozen model predictions for {path}")
                front_errors.append(1000 * np.linalg.norm(xy-front_xy[i], axis=1))
                wrist_errors.append(1000 * np.linalg.norm(relative-wrist_rel[i], axis=1))
                probabilities.append(probability)
            records.append((seeds, phase, levels.argmax(1), fvis.astype(bool), wvis.astype(bool), border,
                            np.concatenate(front_errors), np.concatenate(wrist_errors), np.concatenate(probabilities)))
        file_sha = digest(path)
        shards.append(dict(file=path.name, sha256=file_sha, layout=layout, frames=n))
        split_hash.update((path.name + "\0" + file_sha + "\n").encode())
    seeds, phase, strength, fvis, wvis, border, front, wrist, prob = map(np.concatenate, zip(*records, strict=True))
    detected = prob >= .5
    return dict(layouts=len(seen), frames=len(seeds), seeds=sorted(seen), shard_sha256=split_hash.hexdigest(),
        shards=shards, units="millimetres", statistic="Euclidean error per frame; null group values pool that dimension",
        primary_phases={"initial": -1, "descend": 1, "close": 2},
        front_world_xy=_error_groups(front, seeds, phase, strength, fvis),
        wrist_relative_xyz=_error_groups(wrist, seeds, phase, strength, wvis),
        wrist_contact_border=dict(definition="Visible wrist red mask touches an outermost row or column of the 96x128 input",
            target="Cube centre minus pad midpoint, in fixed gripper axes; Euclidean 3D error",
            groups=wrist_contact_border_errors(wrist, seeds, phase, strength, wvis, border)),
        wrist_visibility=dict(threshold=.5, true_positive=int(np.sum(detected & wvis)),
            true_negative=int(np.sum(~detected & ~wvis)), false_positive=int(np.sum(detected & ~wvis)),
            false_negative=int(np.sum(~detected & wvis)), brier=float(np.mean((prob-wvis.astype(float))**2))))


class InitialXY(FrontXYEstimator):
    """Observe the same estimator used by the normal deployment for one paired episode."""

    def __init__(self, original, predictor=None):
        super().__init__(original, predictor)
        self.calls = 0
        self.original_xy = self.issued_xy = self.heading = None
        self.raw_sha256 = None

    def estimate(self, observation, objects, diagnostics):
        self.calls += 1
        if self.calls == 1:
            self.raw_sha256 = sha256(np.ascontiguousarray(observation["images"]["front"]).tobytes()).hexdigest()
        try:
            poses = super().estimate(observation, objects, diagnostics)
        finally:
            if self.calls == 1 and "red_outline_xy_m" in diagnostics:
                self.original_xy = np.array(diagnostics["red_outline_xy_m"], dtype=float)
                if "red_heading_deg" in diagnostics:
                    self.heading = float(np.deg2rad(diagnostics["red_heading_deg"]))
        if self.calls == 1 and "red" in poses:
            self.issued_xy = np.array(poses["red"].xy_m, dtype=float, copy=True)
            self.heading = float(poses["red"].yaw_rad)
        return poses


class PairedSampler(EpisodeSampler):
    def reset(self, seed):
        case, physics, state, metrics = super().reset(seed)
        body = self.physics[0][0]
        material = body.collision_shapes[0].physical_material
        environment = dict(scene=case.scene, mounts=case.mounts, optics=case.optics, actuator_seed=case.actuator_seed,
                           mass=float(body.mass), friction=[material.static_friction, material.dynamic_friction])
        physical_hash = sha256(json.dumps(environment, sort_keys=True,
                                          default=lambda value: np.asarray(value).tolist()).encode()).hexdigest()
        self.initial_condition = dict(layout_seed=case.layout_seed, actuator_seed=case.actuator_seed,
            randomization_sha256=physical_hash, joints=state["joint_position"].tolist(),
            cube_pose=physics.cubes[0].get_pose().to_transformation_matrix().tolist())
        return case, physics, state, metrics


def _check_matched(first, second):
    for key in ("layout_seed", "actuator_seed", "randomization_sha256"):
        if first[key] != second[key]:
            raise ValueError(f"Frozen control pair differs in {key}")
    for key in ("joints", "cube_pose"):
        np.testing.assert_allclose(first[key], second[key], atol=1e-6, rtol=0, err_msg=f"Unmatched initial {key}")


class ControlPair:
    def __init__(self, root, actor_file, model_file, device, oracle):
        from embodied_project.strategies.neural_contact import local_policy
        actor, meta = local_policy.load_actor(actor_file, task="lift", device="cpu")
        planner = root / "configs" / "policies" / "lift.json"
        if meta["stage"] != "sac" or meta["planner_sha256"] != digest(planner):
            raise ValueError("Frozen control requires the matching Lift SAC actor and planner")
        self.weights = {k: t.detach().cpu().numpy() for k, t in actor.state_dict().items()}
        self.oracle = oracle
        self.front_xy = FrontPredictor.from_checkpoint(model_file, device)
        self.sampler = PairedSampler(root, meta, device, .99, .003, .5, None)
        self.original = self.sampler.policy.planner.estimator

    def run(self, seed):
        branches = [("original", None), ("learned_front_xy", self.front_xy)]
        if self.oracle:
            branches.append(("oracle_xy_diagnostic", lambda _: np.asarray(self.sampler.initial_condition["cube_pose"])[:2, 3]))
        conditions, rows = [], []
        for name, predictor in branches:
            estimator = InitialXY(self.original, predictor)
            self.sampler.policy.planner.estimator = estimator
            _, episode = self.sampler.collect((0, self.weights, seed, seed, float("inf"), False))
            if episode["partial"] or episode["stochastic"]:
                raise RuntimeError(f"Frozen Lift episode did not complete deterministically on layout {seed}")
            condition = self.sampler.initial_condition
            if conditions:
                _check_matched(conditions[0], condition)
            conditions.append(condition)
            xy = estimator.issued_xy
            original = estimator.original_xy
            close, handoff = episode["close_to_lift"], episode["lift_handoff"]
            if rows:
                if (original is None) != (rows[0]["original_xy_m"] is None):
                    raise ValueError(f"The original outline gate differed within pair {seed}")
                if original is not None:
                    np.testing.assert_allclose(original, rows[0]["original_xy_m"], atol=1e-5, rtol=0)
                    np.testing.assert_allclose(estimator.heading, rows[0]["original_heading_rad"], atol=1e-6, rtol=0)
            rows.append(dict(branch=name, seed=seed, perturbation_strength=1., condition=condition,
                raw_initial_rgb_sha256=estimator.raw_sha256,
                initial_xy_m=xy.tolist() if xy is not None else None,
                original_xy_m=original.tolist() if original is not None else None, original_heading_rad=estimator.heading,
                initial_xy_error_mm=float(1000*np.linalg.norm(xy - np.asarray(condition["cube_pose"])[:2, 3]))
                    if xy is not None else None,
                estimator_calls=estimator.calls, initial_pose_accepted=xy is not None,
                planner_rejection=episode["planner_rejection"], reached_close=close is not None,
                close_fingers=close["fingers_now"] if close is not None else None,
                two_fingers_at_close=bool(close is not None and close["fingers_now"] == 2),
                two_fingers_held_at_handoff=bool(handoff and handoff["two_finger_held"]),
                success=episode["success"], control_steps=episode["steps"], neural_decisions=episode["decisions"],
                peak_cube_bottom_m=episode["peak_red_m"]))
        return rows

    def close(self):
        self.sampler.env.close()


def _init_worker(*args):
    global _worker
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _worker = ControlPair(*args)
    Finalize(_worker, _worker.close, exitpriority=10)


def _run_pair(seed):
    return _worker.run(seed)


def summarize_control(pairs):
    baseline = {r[0]["seed"]: r[0] for r in pairs}
    if len(baseline) != len(pairs) or any(r["branch"] != "original" for r in baseline.values()):
        raise ValueError("Repeated or unpaired control layout")
    report = {}
    for branch in zip(*pairs, strict=True):
        name = branch[0]["branch"]
        if any(r["branch"] != name for r in branch) or {r["seed"] for r in branch} != baseline.keys():
            raise ValueError("Frozen control branches use different layouts")
        xy = [r["initial_xy_error_mm"] for r in branch if r["initial_xy_error_mm"] is not None]
        stats = dict(layouts=len(branch), initial_pose_accepted=sum(r["initial_pose_accepted"] for r in branch),
            planner_rejected=sum(r["planner_rejection"] is not None for r in branch),
            reached_close=sum(r["reached_close"] for r in branch),
            initial_xy_error_mm=dict(n=len(xy), median=float(np.median(xy)) if xy else None,
                                     p90=float(np.quantile(xy, .9)) if xy else None))
        for result in ("two_fingers_at_close", "two_fingers_held_at_handoff", "success"):
            gained = [r["seed"] for r in branch if r[result] and not baseline[r["seed"]][result]]
            lost = [r["seed"] for r in branch if not r[result] and baseline[r["seed"]][result]]
            count = sum(r[result] for r in branch)
            stats[result] = dict(count=count, rate=count/len(branch), gained=gained, lost=lost,
                                 change_percentage_points=100*(len(gained)-len(lost))/len(branch))
        report[name] = stats
    return report


def paired_control(root, actor, checkpoint, seeds, output, device, oracle, workers):
    opt = (root, actor, checkpoint, device, oracle)
    pairs = []
    path = output / "control-episodes.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        def consume(results):
            for pair in results:
                for row in pair:
                    print(json.dumps(row, allow_nan=False), file=stream)
                stream.flush()
                pairs.append(pair)
        if workers == 1:
            instance = ControlPair(*opt)
            try:
                consume(map(instance.run, seeds))
            finally:
                instance.close()
        else:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_worker,
                                     initargs=opt) as pool:
                consume(pool.map(_run_pair, seeds))
    return dict(seeds=seeds, deterministic_actor=True, strength=1., action_noise_std_rad=.003,
                episodes_sha256=digest(path), branches=summarize_control(pairs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, help="Frozen local-contact Lift SAC actor for paired control")
    parser.add_argument("--vision-model", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Dataset root or its blind split directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", type=int, help="Inclusive lower bound for the strong held-out control seeds")
    parser.add_argument("--count", type=int, default=32, help="Number of paired layouts, all at full strength")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mode", choices=("both", "perception", "control"), default="both")
    parser.add_argument("--oracle-xy", action="store_true", help="Include a separate diagnostic-only true XY branch")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args(argv)
    perception, control = args.mode != "control", args.mode != "perception"
    if (perception and args.data is None) or (control and (args.actor is None or args.first is None)):
        parser.error("Perception requires --data. Paired control requires --actor and --first.")
    if args.workers < 1 or args.count < 1 or (args.first is not None and args.first < 0):
        parser.error("Invalid control layout count, initial seed or worker count")
    checkpoint = args.vision_model.resolve()
    excluded = fitted_seeds(checkpoint)
    seeds = [] if not control else [args.first + (2-args.first)%3 + 3*i for i in range(args.count)]
    if excluded.intersection(seeds):
        raise ValueError("Paired control layouts overlap visual model fitting or validation")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt = dict(mode=args.mode, vision_model=str(checkpoint), vision_model_sha256=digest(checkpoint),
        actor=str(args.actor.resolve()) if control else None, actor_sha256=digest(args.actor) if control else None,
        select_using_blind=False, input="uncropped raw front RGB resized to 96x128 for the learned initial XY",
        original_heading_and_estimator_gate=True, control_seeds=seeds, oracle_xy_diagnostic=bool(args.oracle_xy))
    write_json(output / "protocol.json", receipt)
    if perception:
        model = load_model(checkpoint, args.device)
        errors = blind_errors(model, args.data.resolve(), excluded, args.device)
        write_json(output / "blind-errors.json", errors)
        del model
    if control:
        result = paired_control(args.root.resolve(), args.actor.resolve(), checkpoint, seeds, output,
                                args.device, args.oracle_xy, args.workers)
        write_json(output / "paired-control.json", result)
    if digest(checkpoint) != receipt["vision_model_sha256"] or (control and digest(args.actor) != receipt["actor_sha256"]):
        raise RuntimeError("A frozen artifact changed during evaluation")


if __name__ == "__main__":
    main()
