"""Paired physical test of early Stack alignment with a frozen BC release policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import feedback
from embodied_project.strategies.metric_contact.sort_wrist_probe import Prefix as ActuatorTrace
from embodied_project.strategies.metric_contact.stack_place_probe import branch_snapshot, compare_prefix
from embodied_project.strategies.neural_contact.sampler import contacting_pads
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import policy
from .collect import truth
from .sampler import RIGHT, StackSampler


METHODS = ("bc", "visual", "oracle", "reverse_oracle")


def visual_error(window):
    """Decode the signed red-minus-green XY and surface gap from the deployed actor input."""
    return np.asarray(window[-1, :3], dtype=np.float32) * .02


def centered_action(bc_action, error_m, *, reverse=False):
    """Replace only XYZ with the existing deterministic placement servo."""
    # The policy clips these three features at six units of .02 m. Give both sources the same range.
    error = np.clip(np.asarray(error_m, dtype=float), -.12, .12)
    motion = policy.alignment_action(error[:2], error[2])[:3]
    result = np.asarray(bc_action, dtype=np.float32).copy()
    result[:3] = -motion if reverse else motion
    return result


def select_action(method, index, ticks, bc_action, window, read_truth):
    if method not in METHODS:
        raise ValueError(f"Unknown probe branch {method}")
    if method == "bc" or index >= ticks:
        return bc_action
    if method == "visual":
        return centered_action(bc_action, visual_error(window))
    return centered_action(bc_action, read_truth(), reverse=method == "reverse_oracle")


def physical_error(sim):
    xy, gap = truth(sim)
    return np.r_[xy, gap]


@torch.inference_mode()
def episode(sampler, seed, method, ticks):
    """Re-execute the frozen prefix in the caller's freshly constructed physical scene."""
    case, physics, state, _ = sampler.reset(seed)
    active, sim = sampler.policy, sampler.env.unwrapped
    prefix = dict(commands=[], snapshot=None, applied=[], qvel=None)
    actuator = ActuatorTrace()
    physics.actuate = actuator.actuator(physics.actuate)
    # The environment exposes the drive targets after actuator noise and joint clipping.
    applied_targets = []
    def record_target(_, info):
        applied_targets.append(np.array(info["executed_target_joint_position"][RIGHT], copy=True))
    physics.observe_transition = record_target
    actions, decisions, entry, after_pulse = [], 0, None, None
    for step in range(1, sim.max_episode_steps + 1):
        obs = sampler.observation(state, case)
        decision = active.prepare(obs)
        early = decision is not None and decisions < ticks
        evidence = None
        if decision is None:
            command = active.act(obs)
            if entry is None:
                prefix["commands"].append(command[RIGHT].copy())
        else:
            if entry is None:
                prefix["snapshot"] = branch_snapshot(sim, state)
                prefix["qvel"] = sim.robots["right"].get_qvel().copy()
                entry = dict(step=step, fingers=contacting_pads(sim, sim.red_cube, sampler.pads["right"]),
                             true_error_m=physical_error(sim).tolist(), visual_error_m=visual_error(decision.window).tolist())
            bc = sampler.actor(torch.as_tensor(decision.window[None], device=sampler.device))[0].cpu().numpy()
            selected = select_action(method, decisions, ticks, bc, decision.window, lambda: physical_error(sim))
            command = active.act(obs, action=selected)
            if not np.allclose(active.last_action, selected, rtol=0, atol=2e-6) or active.last_action[3] != bc[3]:
                raise RuntimeError("Executed precision action or release vote differs from the selected command")
            if early:
                evidence = dict(step=step, tick=int(decision.tick), bc_action=bc.tolist(),
                                executed_action=active.last_action.tolist(), requested_rad=command[RIGHT].tolist(),
                                true_before_m=physical_error(sim).tolist(), visual_before_m=visual_error(decision.window).tolist())
            decisions += 1
        state, _, done, limit, metrics = physics.step(command)
        if len(applied_targets) != step:
            raise RuntimeError("Expected one measured drive target for every physics step")
        if entry is None:
            prefix["applied"].append(applied_targets[-1])
        if evidence is not None:
            after_pulse = physical_error(sim).tolist()
            evidence.update(applied_rad=applied_targets[-1].tolist(), measured_rad=state["joint_position"][RIGHT].tolist(),
                            true_after_m=after_pulse)
            actions.append(evidence)
        failure = active.diagnostics.get("control_failure")
        if done or limit or failure:
            break
    else:
        raise RuntimeError("Stack exceeded the course horizon without a result")
    prefix["terminal"] = branch_snapshot(sim, state)
    prefix["noise"] = actuator.noise_draws
    stage = feedback.diagnostics(active)
    row = dict(method=method, steps=step, decisions=decisions, entered=entry is not None, entry=entry,
               early_actions=actions, true_after_pulse_m=after_pulse, true_final_m=physical_error(sim).tolist(),
               success=bool(metrics["success"]), reason="success" if metrics["success"] else failure or "time_limit",
               final_supported=bool(metrics["stack_supported"]), final_stable=bool(metrics["stable"]),
               final_robot_contact=bool(metrics["robot_contact"]), final_streak=int(metrics["success_streak"]),
               release_started=bool(active.release_started), release_by_vote=bool(active.opened_by_vote),
               stage_feedback=stage)
    return row, sampler.condition, prefix


def _max_difference(a, b):
    if np.shape(a) != np.shape(b):
        return None
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0.))


def audit_pair(initial, condition, baseline, candidate):
    result = compare_prefix(baseline, candidate)
    result["condition_matched"] = (initial["sha256"] == condition["sha256"] and all(
        np.allclose(initial[k], condition[k], atol=1e-6, rtol=0) for k in ("joints", "cubes")))
    common = min(len(baseline["noise"]), len(candidate["noise"]))
    result["common_noise_steps"] = common
    result["common_noise_matched"] = (bool(baseline["noise"]) == bool(candidate["noise"])
                                      and baseline["noise"][:common] == candidate["noise"][:common])
    result["common_noise_sha256"] = sha256(b"".join(candidate["noise"][:common])).hexdigest()
    applied = _max_difference(baseline["applied"], candidate["applied"])
    result["applied_prefix_max_rad"] = applied
    velocities = (baseline["qvel"], candidate["qvel"])
    velocity_match = all(v is None for v in velocities)
    if all(v is not None for v in velocities):
        dq = _max_difference(*velocities)
        result["entry_qvel_max_rad_s"] = dq
        velocity_match = dq is not None and dq <= .02
    terminal_match = True
    if baseline["snapshot"] is None and candidate["snapshot"] is None:
        # These are real terminal observations from runs with no precision action, not handoffs.
        result["terminal_without_entry"] = compare_prefix(
            dict(commands=[], snapshot=baseline["terminal"]), dict(commands=[], snapshot=candidate["terminal"]))
        terminal_match = result["terminal_without_entry"]["matched"]
    result["matched"] = bool(result["matched"] and result["condition_matched"] and result["common_noise_matched"]
                             and applied is not None and applied <= 2e-5 and velocity_match and terminal_match)
    return result


def summarize(layouts):
    groups = {}
    for method in METHODS:
        pairs = [(layout["seed"], layout["branches"]["bc"], layout["branches"][method]) for layout in layouts]
        valid = [(seed, a, b) for seed, a, b in pairs if b["audit"]["matched"]]
        gained = [seed for seed, a, b in valid if b["success"] and not a["success"]]
        lost = [seed for seed, a, b in valid if a["success"] and not b["success"]]
        entered = [(a, b) for _, a, b in valid if b["entered"]]
        differences = []
        for a, b in entered:
            ea, eb = a["true_after_pulse_m"], b["true_after_pulse_m"]
            if ea is not None and eb is not None:
                differences.append(1000 * (np.linalg.norm(eb[:2]) - np.linalg.norm(ea[:2])))
        groups[method] = dict(layouts=len(pairs), matched=len(valid), entered=len(entered),
                              successes=sum(b["success"] for _, _, b in pairs),
                              matched_successes=sum(b["success"] for _, _, b in valid),
                              matched_successes_given_entry=sum(b["success"] for _, b in entered),
                              gained=gained, lost=lost, net_gained=len(gained)-len(lost),
                              unmatched=[s for s, _, b in pairs if not b["audit"]["matched"]],
                              mean_after_pulse_xy_minus_bc_mm=float(np.mean(differences)) if differences else None)
    return groups


class Worker:
    def __init__(self, root, bc, signature, device, noise, ticks):
        if digest(bc) != signature:
            raise ValueError("Stack BC checkpoint changed before probe initialization")
        self.actor, self.meta = policy.load_actor(bc, task="stack")
        self.root, self.device, self.noise, self.ticks = root, device, noise, ticks

    def run(self, seed):
        branches = {}
        for method in METHODS:
            sampler = StackSampler(self.root, self.meta, self.device, 1., self.noise, 0., None)
            with closing(sampler.env):
                sampler.actor.load_state_dict(self.actor.state_dict())
                row, condition, prefix = episode(sampler, seed, method, self.ticks)
            if method == "bc":
                initial, reference = condition, prefix
            row["audit"] = audit_pair(initial, condition, reference, prefix)
            row["condition_sha256"] = condition["sha256"]
            branches[method] = row
            baseline = branches["bc"]
            row["paired_success_minus_bc"] = int(row["success"]) - int(baseline["success"]) if row["audit"]["matched"] else None
            row["after_pulse_xy_minus_bc_mm"] = None
            if row["audit"]["matched"] and row["entered"] and baseline["entered"]:
                distance = np.linalg.norm(row["true_after_pulse_m"][:2])
                baseline_distance = np.linalg.norm(baseline["true_after_pulse_m"][:2])
                row["after_pulse_xy_minus_bc_mm"] = float(1000 * (distance - baseline_distance))
        return dict(seed=seed, strength=(0., .55, 1.)[seed % 3], initial=initial, branches=branches)


def initialize(*args):
    global _worker
    _worker = Worker(*args)


def run_seed(seed):
    return _worker.run(seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--bc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--ticks", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--noise", type=float, default=DEFAULT_ACTION_NOISE_STD_RAD)
    args = parser.parse_args(argv)
    if (min(args.count, args.stride, args.workers, args.ticks) < 1 or args.first < 0
            or args.ticks > policy.MIN_TICKS or not np.isfinite(args.noise) or args.noise < 0):
        parser.error("Use positive layout, worker and pulse counts, at most eight early decisions, and valid noise")
    root = args.root.resolve()
    bc, output = (root / args.bc).resolve(), (root / args.output).resolve()
    signature = digest(bc)
    _, meta = policy.load_actor(bc, task="stack")
    if meta["stage"] != "metric_stack_physical_bc":
        parser.error("--bc must point to the frozen Stack placement imitation checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(format="stack_early_alignment_probe_v1", bc_sha256=signature, stage=meta["stage"],
                    dependencies={n: meta.get(n+"_sha256") for n in ("prefix", "vision", "alignment")},
                    feedback=meta.get("feedback", {}), retry_monitor_sha256=feedback.recorded_retry_fingerprint(meta),
                    first=args.first, count=args.count, stride=args.stride, ticks=args.ticks, noise_rad=args.noise,
                    device=args.device, methods=list(METHODS), source_sha256=digest(__file__),
                    comparison="Fresh seeded physical scene per branch. Replace early XYZ only; always use current frozen BC vote and suffix.")
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != protocol:
        parser.error("This output already contains a different probe protocol")
    write_json(manifest, protocol)
    scenes = output / "scenes"
    scenes.mkdir(exist_ok=True)
    seeds = [args.first + i * args.stride for i in range(args.count)]
    prior = [json.loads((scenes / f"{s}.json").read_bytes()) for s in seeds if (scenes / f"{s}.json").is_file()]
    pending = [s for s in seeds if not (scenes / f"{s}.json").is_file()]
    setup = (root, bc, signature, args.device, args.noise, args.ticks)
    pool = None
    try:
        if pending and args.workers > 1:
            pool = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=initialize, initargs=setup)
            futures = [pool.submit(run_seed, seed) for seed in pending]
            results = (future.result() for future in as_completed(futures))
        elif pending:
            initialize(*setup)
            results = map(run_seed, pending)
        else:
            results = ()
        # Atomic per-layout records are authoritative if a previous process stopped mid-line.
        with (output / "layouts.jsonl").open("w", encoding="utf-8") as stream:
            for row in prior:
                print(json.dumps(row, allow_nan=False), file=stream)
            stream.flush()
            for row in results:
                write_json(scenes / f"{row['seed']}.json", row)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                prior.append(row)
                print(json.dumps(dict(completed=len(prior), total=len(seeds), seed=row["seed"],
                                      successes={k: v["success"] for k, v in row["branches"].items()},
                                      matched=all(v["audit"]["matched"] for v in row["branches"].values()))), flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    summary = summarize(sorted(prior, key=lambda row: row["seed"]))
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
