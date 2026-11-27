"""Compare frozen contact-RL checkpoints on the preregistered, paired blind layouts."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.hybrid.movement import load_movement
from embodied_project.strategies.hybrid.rollouts import Rollouts, frozen_check
from embodied_project.workspace import PROJECT_ROOT, provenance, write_json


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def policy_id(model):
    # policy_for uses the task, frozen sources, stride and float32 contact weights.
    contract = {k: model[k] for k in ("format", "task", "sources", "camera_stride")}
    signature = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    return sha256(signature + b"\0" + np.asarray(model["weights"], dtype="<f4").tobytes()).hexdigest()


def read_run(run, task, checkpoints, models):
    """Freeze a run before examining blind outcomes, including rejected-update plateaus."""
    rows = []
    if (run / "metrics.jsonl").is_file():
        rows = list(json_lines(run / "metrics.jsonl"))
    if [r["attempt"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{run}: metrics must start at zero with consecutive attempts")
    interrupted = {r["attempt"] for r in rows if r.get("partial") or r.get("completed") is False}
    numbered = (run / "retained-000.json").is_file()
    if numbered:
        # A partial final search may still have a metrics row. It has no frozen snapshot.
        for row in rows:
            snapshot = run / f"retained-{row['attempt']:03}.json"
            if not snapshot.is_file():
                if row.get("retained_sha256") or row.get("completed") is True:
                    raise ValueError(f"{snapshot}: recorded checkpoint missing")
                interrupted.add(row["attempt"])
    elif (run / "episodes.jsonl").is_file():
        interrupted.update(r["attempt"] for r in json_lines(run / "episodes.jsonl")
                           if r.get("partial") and r["attempt"] < len(rows))
    if interrupted and interrupted != {len(rows) - 1}:
        raise ValueError(f"{run}: incomplete attempt before the end of the trace")
    if interrupted:
        rows.pop()

    snapshots = {}
    retained = run / "initial.json"
    current = None
    source_attempt = 0
    for row in rows:
        attempt = row["attempt"]
        if type(row["accepted"]) is not bool or (attempt == 0 and row["accepted"]):
            raise ValueError(f"{run}: invalid acceptance at attempt {attempt}")
        if row["accepted"]:
            retained = run / f"proposal-{attempt:03}.json"
            source_attempt = attempt
        if current is None or row["accepted"]:
            current = load_movement(retained, task)
            key = policy_id(current)
            contract = (current["sources"], current["camera_stride"], current["parent_sha256"])
            if attempt == 0:
                initial_contract = contract
            elif contract != initial_contract:
                raise ValueError(f"{retained}: a frozen policy component or supervised parent changed")
        checkpoint = run / f"retained-{attempt:03}.json" if numbered else retained
        if numbered:
            if row.get("retained_sha256") and digest(checkpoint) != row["retained_sha256"]:
                raise ValueError(f"{checkpoint}: retained checksum mismatch")
            if policy_id(load_movement(checkpoint, task)) != key:
                raise ValueError(f"{checkpoint}: differs from the latest accepted proposal")
        if attempt in checkpoints:
            models.setdefault(key, current)
            snapshots[attempt] = dict(status="available", policy_id=key, source_attempt=source_attempt,
                                      file=checkpoint.name, sha256=digest(checkpoint))
    if rows and policy_id(load_movement(run / "candidate.json", task)) != key:
        raise ValueError(f"{run}: final candidate differs from the retained policy")
    for attempt in checkpoints:
        if attempt not in snapshots:
            snapshots[attempt] = dict(status="missing", last_completed_attempt=len(rows) - 1 if rows else None)
    return snapshots


def validate_protocol(protocol):
    methods = protocol.get("methods", ["control", "revised"])
    optimizers = protocol["optimization_seeds"]
    checkpoints = protocol["checkpoints"]
    blind = protocol["blind_monitor_seeds"]
    if len(methods) != 2 or set(methods) != {"control", "revised"}:
        raise ValueError("The paired study requires control and revised methods")
    if not optimizers or len(set(optimizers)) != len(optimizers):
        raise ValueError("Optimization seeds must be nonempty and unique")
    if checkpoints != [0, 4, 8]:
        raise ValueError("Expected preregistered checkpoints at attempts 0, 4 and 8")
    if len(blind) != 32 or len(set(blind)) != 32 or not all(type(s) is int for s in blind):
        raise ValueError("The blind monitor requires 32 distinct integer layout seeds")
    held = set(protocol["develop_seeds"]) | set(protocol["course_seeds"])
    for name in ("alignment_seeds", "selection_seeds"):
        held.update(protocol.get(name, []))
    if held.intersection(blind) or any(100_000 <= seed < 900_000 for seed in blind):
        raise ValueError("Blind layouts overlap training, development, selection or course layouts")
    return methods, optimizers, checkpoints, blind


def paired(before, after, seeds, optimizer_seeds):
    """One statistical unit per physical layout, shared across optimization seeds."""
    first, second = np.asarray(before, dtype=int), np.asarray(after, dtype=int)
    if first.shape != second.shape or first.shape != (len(optimizer_seeds), len(seeds)):
        raise ValueError("Expected one paired outcome per optimizer and physical layout")
    effect = (second - first).mean(axis=0)
    draws = np.random.default_rng(0).integers(len(seeds), size=(10_000, len(seeds)))
    ci = np.quantile(effect[draws].mean(axis=1), [.025, .975])
    result = dict(status="available", layouts=len(seeds), optimizer_seeds=optimizer_seeds,
                  before_success_rate=float(first.mean()), after_success_rate=float(second.mean()),
                  delta_success_rate=float(effect.mean()), layout_bootstrap_95=ci.tolist(),
                  gained_layouts=[s for s, d in zip(seeds, effect) if d > 0],
                  lost_layouts=[s for s, d in zip(seeds, effect) if d < 0],
                  unchanged_layouts=int(np.sum(effect == 0)), layout_mean_deltas=effect.tolist())
    if len(optimizer_seeds) == 1:
        gained, lost = len(result["gained_layouts"]), len(result["lost_layouts"])
        n = gained + lost
        result["mcnemar_exact_two_sided_p"] = min(1., 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n)
    return result


def assess(root, study, device, workers):
    path = study / "protocol.json"
    protocol = json.loads(path.read_bytes())
    methods, optimizers, checkpoints, blind = validate_protocol(protocol)
    noise = float(protocol.get("action_noise_std_rad", .003))
    if workers < 1 or not np.isfinite(noise) or noise < 0:
        raise ValueError("Invalid rollout workers or actuation noise")
    models, runs = {}, {}
    for method in methods:
        for seed in optimizers:
            name = f"{method}-{seed}"
            runs[name] = read_run(study / name, protocol["task"], checkpoints, models)
    starts = {run[0]["policy_id"] for run in runs.values() if run[0]["status"] == "available"}
    if len(starts) > 1:
        raise ValueError("Different initial policies would confound the method comparison")

    episodes = {}
    if models:
        with Rollouts(root, device, workers, noise, study / "stop.request") as runner:
            episodes = frozen_check(runner, models, blind)
    outcomes = {}
    for key, rows in episodes.items():
        if [row["seed"] for row in rows] != blind or any(type(r["success"]) is not bool for r in rows):
            raise ValueError(f"{key}: expected a complete paired task-success record for every blind layout")
        outcomes[key] = [r["success"] for r in rows]
    for snapshots in runs.values():
        for entry in snapshots.values():
            if entry["status"] == "available":
                outcome = outcomes[entry["policy_id"]]
                rates = {}
                for level, name in enumerate(("nominal", "moderate", "full")):
                    group = [v for seed, v in zip(blind, outcome) if seed % 3 == level]
                    rates[name] = dict(successes=sum(group), layouts=len(group))
                entry.update(successes=sum(outcome), layouts=len(blind), success_rate=sum(outcome) / len(blind),
                             by_randomization_strength=rates)

    def compare(source, target, training_seeds):
        a, b, missing = [], [], []
        for seed in training_seeds:
            for (method, attempt), dest in ((source, a), (target, b)):
                snapshot = runs[f"{method}-{seed}"][attempt]
                if snapshot["status"] == "missing":
                    missing.append(dict(method=method, optimization_seed=seed, attempt=attempt))
                else:
                    dest.append(outcomes[snapshot["policy_id"]])
        if missing:
            return dict(status="missing", missing_checkpoints=missing)
        return paired(a, b, blind, training_seeds)

    contrasts = []
    for method in methods:
        for a, b in ((0, 4), (4, 8), (0, 8)):
            contrasts.append(((method, a), (method, b)))
    for attempt in checkpoints:
        contrasts.append((("control", attempt), ("revised", attempt)))
    comparisons = []
    for source, target in contrasts:
        comparisons.append(dict(before=source, after=target,
                                per_optimization_seed={seed: compare(source, target, [seed]) for seed in optimizers},
                                pooled_by_layout=compare(source, target, optimizers)))
    output = study / "blind_assessment.json"
    write_json(output, dict(task=protocol["task"], protocol_sha256=digest(path),
                            assessor_sha256=digest(Path(__file__)), environment=provenance(root),
                            blind_layouts=blind, action_noise_std_rad=noise, unique_policies=len(episodes),
                            physical_episodes=sum(map(len, episodes.values())), checkpoints=runs,
                            comparisons=comparisons, episodes_by_policy=episodes,
                            uncertainty="Percentile bootstrap of 32 paired layouts, conditional on the observed optimization seeds. Intervals can degenerate with no observed differences."))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    print(assess(args.root.resolve(), args.study.resolve(), args.device, args.workers), flush=True)


if __name__ == "__main__":
    main()
