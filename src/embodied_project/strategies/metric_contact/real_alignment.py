"""Audit human targets against the live six-axis controller on recorded EAI RGB and joints."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from embodied_project.conventions import ARM_INDEX, JOINT_NAMES
from embodied_project.controllers.demonstrations import DEMOS
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import CONTROL_HZ
from embodied_project.strategies.hybrid.demonstrations import contact_segments
from embodied_project.strategies.neural_contact.model import ACTION_LIMITS
from embodied_project.strategies.tabletop.policy import PICK_TICKS
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import feedback, imitation, policy, teacher


EPS_RAD = 2e-6


def segments(task, arms, targets):
    result = {}
    for i, arm in enumerate(arms):
        portions = contact_segments(targets[:, 6*i+5], task)
        for phase in teacher.PHASES[task]:
            if phase in portions:
                first, last = portions[phase]
                result[arm, phase] = np.arange(first+1, last+1)
    return result


def replay_starts(task, sections):
    """An alternate start aligns the first right close without repeating/skipping any later exposure."""
    starts = {"recorded_start": 0}
    close = sections.get(("right", 2))
    if close is not None:
        preceding = sum(p[-1] for p in DEMOS["stack"].phases[:2]) if task == "stack" else sum(PICK_TICKS[:2])
        starts["close_anchor"] = max(0, int(close[0]) - preceding)
    left_close = sections.get(("left", 2))
    if task == "sort" and left_close is not None:
        # Diagnostic only. A human can operate the left arm before the sequential robot is clear.
        starts["isolated_left_pick"] = max(0, int(left_close[0]) - sum(PICK_TICKS[:2]))
    return starts


def fits(nominal, recorded):
    """All six commanded axes must round-trip, including physical joint bounds."""
    recovered = policy.decode_action(nominal, policy.encode_action(nominal, recorded))
    return np.abs(recovered - recorded) <= EPS_RAD


def compare_phase(ticks, recorded, visited):
    stats = dict(human_ticks=len(ticks), controller_ticks=len(visited), overlap=0, exact=0,
                 any_timing=0, within_one_degree=0, max_axis_gap_sum_rad=0.,
                 four_consecutive=False, outside_by_joint=[0]*6)
    if not len(ticks) or not visited:
        return stats
    clock = np.array([i for i, _ in visited])
    nominal = np.stack([q for _, q in visited])
    common = np.flatnonzero(np.isin(clock, ticks))
    if len(common):
        base, target = nominal[common], recorded[clock[common]]
        gap = np.abs(policy.decode_action(base, policy.encode_action(base, target)) - target)
        valid = gap <= EPS_RAD
        matched = clock[common[valid.all(axis=1)]]
        stats.update(overlap=len(common), exact=len(matched), outside_by_joint=(~valid).sum(axis=0).tolist(),
                     within_one_degree=int((gap.max(axis=1) <= np.deg2rad(1.)).sum()),
                     max_axis_gap_sum_rad=float(gap.max(axis=1).sum()),
                     four_consecutive=any(len(run) >= policy.HISTORY for run in
                                          np.split(matched, np.flatnonzero(np.diff(matched) != 1)+1)))
    # Optimistic timing diagnostic. These different-time pairs are never exported as actions.
    free = fits(nominal[None, :, :], recorded[ticks, None, :]).all(axis=2)
    stats["any_timing"] = int(free.any(axis=1).sum())
    return stats


def group_name(key):
    arm, phase = key
    return f"{arm}/{policy.PHASE_NAMES[policy.PHASES.index(phase)]}"


def add_joint_labels(rows, split, episode, arms, indices, measured, recorded, sections):
    for (arm, phase), ticks in sections.items():
        j = arms.index(arm)*6
        rows.append(dict(split=np.full(len(ticks), split), episode=np.full(len(ticks), episode),
                         arm=np.full(len(ticks), ARM_INDEX[arm]), phase=np.full(len(ticks), phase),
                         control_tick=ticks, source_frame=indices[ticks],
                         measured_rad=measured[ticks, j:j+6], recorded_rad=recorded[ticks, j:j+6]))


def joint_summary(arrays, arms, phases):
    result = {}
    for arm in arms:
        for phase in phases:
            selected = (arrays["arm"] == ARM_INDEX[arm]) & (arrays["phase"] == phase)
            delta = arrays["recorded_rad"][selected] - arrays["measured_rad"][selected]
            episodes, lengths = np.unique(arrays["episode"][selected], return_counts=True)
            result[group_name((arm, phase))] = dict(episodes=len(episodes), ticks=len(delta),
                median_ticks=float(np.median(lengths)) if len(lengths) else None,
                within_auxiliary_limits=int(np.all(np.abs(delta) <= ACTION_LIMITS, axis=1).sum()))
    return result


def replay(controller, data, episode, start, indices, measured, recorded, sections, candidates, *, left_only=False):
    controller.reset()
    if left_only:
        controller.planner.retry_grasp("left")
    arms = data.layout.arms
    rows = [ARM_INDEX[a] for a in arms]
    visited = defaultdict(list)
    joint = np.zeros((2, 6), dtype=np.float32)
    with closing(data.synchronized_frames_at(episode, data.layout.cameras, indices[start:])) as images:
        for tick, (frame, rgb) in enumerate(images, start):
            if frame != indices[tick]:
                raise ValueError("Camera exposure and recorded target are not synchronized")
            joint[rows] = measured[tick].reshape(-1, 6)
            obs = dict(joint_position=joint.copy(), images={c: rgb[c] for c in controller.required_cameras})
            decision = controller.prepare(obs)
            if decision is None:
                controller.act(obs)
            else:
                key = (decision.arm, decision.phase)
                j = arms.index(decision.arm)*6
                target = recorded[tick, j:j+6]
                action = policy.encode_action(decision.nominal, target)
                issued = controller.act(obs, action=action)[ARM_INDEX[decision.arm]]
                visited[key].append((tick, decision.nominal.copy()))
                window = sections.get(key)
                if (not left_only and window is not None and window[0] <= tick <= window[-1]
                        and np.all(np.abs(issued-target) <= EPS_RAD)):
                    candidates.append(dict(episode=episode, start_tick=start, source_frame=int(frame), control_tick=tick,
                        arm=ARM_INDEX[decision.arm], phase=decision.phase, window=decision.window.copy(),
                        nominal_rad=decision.nominal.copy(), recorded_rad=target.copy(), action=action.copy()))
            if controller.diagnostics.get("control_failure"):
                break
    report = {}
    for arm in (("left",) if left_only else arms):
        j = arms.index(arm)*6
        for phase in teacher.PHASES[data.layout.task]:
            key = (arm, phase)
            report[group_name(key)] = compare_phase(sections.get(key, ()), recorded[:, j:j+6], visited[key])
    diagnostics = controller.diagnostics
    return dict(start_tick=start, last_tick=tick, end=diagnostics.get("control_failure", "end_of_recording"),
                grasp=diagnostics.get(data.layout.task+"_grasp", {}), phases=report)


def totals(runs):
    result = {}
    for key in sorted({key for r in runs for key in r["phases"]}):
        values = [r["phases"][key] for r in runs]
        result[key] = {field: sum(v[field] for v in values)
                       for field in ("human_ticks", "controller_ticks", "overlap", "exact", "any_timing", "within_one_degree")}
        count = result[key]["overlap"]
        result[key]["mean_unreachable_max_axis_rad"] = sum(v["max_axis_gap_sum_rad"] for v in values)/count if count else None
        result[key].update(episodes_entered=sum(v["controller_ticks"] > 0 for v in values),
            episodes_with_four_consecutive=sum(v["four_consecutive"] for v in values),
            outside_by_joint=np.sum([v["outside_by_joint"] for v in values], axis=0).tolist())
    return dict(episodes=len(runs), ends=dict(Counter(r["end"] for r in runs)), phases=result)


@torch.inference_mode()
def audit_task(root, out, task, recipe, train_sample, validation_sample):
    options = recipe["tasks"][task]
    cfg = recipe["contact"]
    vision_sha = digest(root/options["bundle"])
    data, cal, meta = imitation.real_source(root, task, cfg["seed"], cfg["camera_stride"], vision_sha)
    splits = meta["episodes"]
    sampled = {"train": splits["train"][:train_sample], "validation": splits["validation"][:validation_sample]}
    controls = feedback.control_fields(task, {}, options["feedback"])
    controller = policy.build_policy(root, task, policy.LocalActor(), options["bundle"], "cpu", cfg["camera_stride"], **controls)
    out.mkdir(exist_ok=True)
    episodes, joints, candidates = [], [], []
    for split, count in (("train", train_sample), ("validation", validation_sample)):
        for pos, episode in enumerate(splits[split]):
            idx, q, u = imitation.real_controls(data, episode, cal)
            portions = segments(task, data.layout.arms, u)
            add_joint_labels(joints, split, episode, data.layout.arms, idx, q, u, portions)
            if pos >= count:
                continue
            modes, by_start = {}, {}
            for name, start in replay_starts(task, portions).items():
                left_only = name == "isolated_left_pick"
                key = start, left_only
                if key not in by_start:
                    offset = len(candidates)
                    by_start[key] = replay(controller, data, episode, start, idx, q, u, portions, candidates, left_only=left_only)
                    for item in candidates[offset:]:
                        item["split"] = split
                modes[name] = by_start[key]
            episodes.append(dict(episode=episode, split=split, runs=modes))
            print(f"{task} {split} {episode}  {modes['recorded_start']['end']}", flush=True)
    arrays = {k: np.concatenate([row[k] for row in joints]) for k in joints[0]}
    imitation.atomic_npz(out/"human_targets.npz", arrays)
    candidate_arrays = {k: np.stack([r[k] for r in candidates]) for k in candidates[0]} if candidates else {}
    imitation.atomic_npz(out/"paired_candidates.npz", dict(count=np.int64(len(candidates)), **candidate_arrays))
    joint_stats = {}
    for split in ("train", "validation"):
        selected = arrays["split"] == split
        joint_stats[split] = joint_summary({k:v[selected] for k,v in arrays.items()}, data.layout.arms, teacher.PHASES[task])
    replay_stats = {mode: totals([r["runs"][mode] for r in episodes if mode in r["runs"]])
                    for mode in sorted({mode for r in episodes for mode in r["runs"]})}
    path = out/"real_aux_pilot.npz"
    imitation.write_real_features(path, data, cal, controller.sensor, meta, sampled=sampled)
    groups, _ = imitation.read_arrays(path, meta, physical=False)
    aux_windows = {split:len(group["actions"]) for split, group in groups.items()}
    write_json(out/"replays.json", episodes)
    return dict(task=task, fps=data.fps, episodes=len(data.episodes), source_frames=data.info["total_frames"],
                splits={k:list(v) for k,v in splits.items()}, dataset_info_sha256=digest(data.root/"meta/info.json"),
                joint_fields=list(data.layout.joint_fields), calibration=meta["calibration"], sampled=sampled,
                calibration_sha256=meta["calibration_sha256"], vision=options["bundle"], vision_sha256=vision_sha,
                planner_sha256=digest(root/f"configs/policies/{task}.json"), **controls, joint_labels=joint_stats,
                replays=replay_stats, auxiliary_windows=aux_windows, candidate_windows=len(candidates),
                distinct_candidate_exposures=len({(r["episode"],r["source_frame"],r["arm"],r["phase"]) for r in candidates}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-replays", type=int, default=4)
    parser.add_argument("--validation-replays", type=int, default=2)
    args = parser.parse_args(argv)
    if min(args.train_replays, args.validation_replays) < 1:
        parser.error("Select at least one training and validation trajectory for RGB replay")
    root = PROJECT_ROOT
    recipe = yaml.safe_load((root/"configs/training/metric-imitation.yaml").read_bytes())
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    out = (root/args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = dict(control_hz=CONTROL_HZ, joint_order=list(JOINT_NAMES), residual_limits_rad=policy.LOCAL_LIMITS.tolist(),
        source="Recorded EAI images, measured joints and issued targets; nominal hardware calibration",
        phase_labels="Estimated from recorded gripper targets; no contact or task outcome labels",
        replay="Exogenous human observations at 20 Hz; bounded recorded target used for local actions; no physics or learning",
        close_anchor="Offline start aligned to the first right closing event, when preceding footage permits",
        isolated_left_pick="Sort diagnostic only. Fresh left leg assumes right already finished; never supplies training labels.",
        any_timing="Unrestricted cross-time comparison within the executed arm/phase; diagnostic only", tasks={})
    for task in recipe["tasks"]:
        report["tasks"][task] = audit_task(root, out/task, task, recipe, args.train_replays, args.validation_replays)
    write_json(out/"summary.json", report)


if __name__ == "__main__":
    main()
