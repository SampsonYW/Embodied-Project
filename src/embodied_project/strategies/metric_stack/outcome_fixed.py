"""Select a constant Cartesian compensation for frozen Stack BC, then test it on new layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.policy.artifacts import digest
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import outcome_probe, policy
from .sac import excluded_layouts
from .sampler import StackSampler


# Insertion order decides ties between nonzero offsets of equal magnitude.
BIASES_MM = {"zero": (0., 0., 0.), "plus_x": (.35, 0., 0.), "minus_x": (-.35, 0., 0.),
             "plus_y": (0., .35, 0.), "minus_y": (0., -.35, 0.),
             "plus_z": (0., 0., .35), "minus_z": (0., 0., -.35)}
RULE = "Highest full-course successes; smaller Euclidean bias; then declared candidate order."
SELECTION_FORMAT = "stack_frozen_bc_fixed_world_bias_selection_v1"


def biased_action(bc_action, bias_mm):
    """Add the world-frame bias before projecting onto the two-millimetre motion ball."""
    if not any(bias_mm):
        return bc_action
    xyz = bc_action[..., :3] + bc_action.new_tensor(bias_mm) / (1000 * policy.STEP_M)
    scale = torch.linalg.vector_norm(xyz, dim=-1, keepdim=True).clamp_min(1.)
    return torch.cat((xyz / scale, bc_action[..., 3:]), dim=-1)


class FixedBiasActor(torch.nn.Module):
    def __init__(self, bc, name):
        super().__init__()
        self.bc = bc
        self.bias_mm = BIASES_MM[name]
        self.actions = []

    def forward(self, window):
        original = self.bc(window)
        corrected = biased_action(original, self.bias_mm)
        self.actions.append(torch.stack((original[0], corrected[0])).detach().cpu().tolist())
        return corrected


def check_tuning_seeds(seeds):
    if len(set(seeds)) != 18 or len(seeds) != 18 or np.bincount(np.asarray(seeds) % 3, minlength=3).tolist() != [6, 6, 6]:
        raise ValueError("Selection requires 18 different layouts, six in each of the three disturbance levels")


def winner(scores):
    if set(scores) != set(BIASES_MM):
        raise ValueError("The tuning scores must cover all seven predeclared fixed biases")
    return max(BIASES_MM, key=lambda name: (scores[name], -sum(v*v for v in BIASES_MM[name])))


def load_selection(directory, bc_sha, evaluation_seeds):
    path = Path(directory) / "selection.json"
    selected = json.loads(path.read_bytes())
    if selected.get("format") != SELECTION_FORMAT or selected.get("bc_sha256") != bc_sha:
        raise ValueError("The frozen selection does not belong to this Stack BC")
    check_tuning_seeds(selected["tuning_seeds"])
    if set(selected["tuning_seeds"]).intersection(evaluation_seeds):
        raise ValueError("Evaluation and tuning layouts overlap")
    if (selected.get("rule") != RULE or selected.get("candidate_order") != list(BIASES_MM)
            or selected.get("candidate_biases_mm") != {k: list(v) for k, v in BIASES_MM.items()}
            or selected["name"] != winner(selected["tuning_successes"])
            or selected["bias_mm"] != list(BIASES_MM[selected["name"]])):
        raise ValueError("Frozen selection differs from its declared seven-candidate comparison")
    for file, key in (("protocol.json", "tuning_protocol_sha256"), ("layouts.jsonl", "tuning_layouts_sha256")):
        if digest(Path(directory) / file) != selected[key]:
            raise ValueError(f"The tuning artifact {file} has changed since selection")
    return selected, digest(path)


class Worker:
    def __init__(self, root, bc, bc_sha, names, device):
        if digest(bc) != bc_sha:
            raise ValueError("Stack BC changed before the fixed comparison")
        self.bc, self.meta = policy.load_actor(bc, task="stack")
        self.root, self.names, self.device = root, names, device

    def run(self, seed):
        branches = {}
        for name in self.names:
            sampler = StackSampler(self.root, self.meta, self.device, 1., DEFAULT_ACTION_NOISE_STD_RAD, 0., None)
            with closing(sampler.env):
                sampler.actor.load_state_dict(self.bc.state_dict())
                sampler.actor = FixedBiasActor(sampler.actor, name)
                # The base episode issues this readout on every precision decision. Its handoff,
                # release guard and programmed tail remain those of the published BC checkpoint.
                row, condition, prefix = outcome_probe.episode(sampler, seed, "bc", ticks=0)
                actions = sampler.actor.actions
            if len(actions) != row["decisions"]:
                raise RuntimeError("Missing a frozen BC action in the fixed-bias trace")
            del row["early_actions"], row["true_after_pulse_m"], row["method"]
            if name == "zero":
                initial, reference = condition, prefix
            row.update(audit=outcome_probe.audit_pair(initial, condition, reference, prefix),
                       condition_sha256=condition["sha256"], bc_and_corrected_actions=actions)
            branches[name] = row
        return dict(seed=seed, strength=(0., .55, 1.)[seed % 3], initial=initial, branches=branches)


def initialize(*args):
    global _worker
    _worker = Worker(*args)


def run_seed(seed):
    return _worker.run(seed)


def summarize(layouts, names):
    groups = {}
    for name in names:
        pairs = [(r["seed"], r["branches"]["zero"], r["branches"][name]) for r in layouts]
        matched = [(s, a, b) for s, a, b in pairs if b["audit"]["matched"]]
        wins = sum(b["success"] for _, _, b in pairs)
        groups[name] = dict(layouts=len(pairs), successes=wins, course_success_rate=wins/len(pairs),
                            entered=sum(b["entered"] for _, _, b in pairs), matched=len(matched),
                            unmatched=[s for s, _, b in pairs if not b["audit"]["matched"]],
                            gained_vs_bc=[s for s, a, b in matched if b["success"] and not a["success"]],
                            lost_vs_bc=[s for s, a, b in matched if a["success"] and not b["success"]])
    return groups


def stream_layouts(output, seeds, setup, workers):
    completed = {}
    log = output / "layouts.jsonl"
    with log.open("a+b") as stream:
        stream.seek(0)
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # A process stopped part way through the last append. Earlier rows are complete.
                stream.seek(start)
                stream.truncate()
                break
            row = json.loads(line)
            if row["seed"] not in seeds or row["seed"] in completed:
                raise ValueError("Duplicate or unexpected stored layout")
            completed[row["seed"]] = row
        pending = [s for s in seeds if s not in completed]
        pool = None
        try:
            if pending and workers > 1:
                pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=initialize, initargs=setup)
                futures = [pool.submit(run_seed, seed) for seed in pending]
                results = (future.result() for future in as_completed(futures))
            elif pending:
                initialize(*setup)
                results = map(run_seed, pending)
            else:
                results = ()
            for row in results:
                stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
                stream.flush()
                completed[row["seed"]] = row
                print(json.dumps(dict(seed=row["seed"], completed=len(completed), total=len(seeds),
                                      successes={k: v["success"] for k, v in row["branches"].items()},
                                      matched=all(v["audit"]["matched"] for v in row["branches"].values()))), flush=True)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
    return [completed[s] for s in seeds]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--bc", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--from-selection", type=Path)
    args = p.parse_args(argv)
    if min(args.count, args.stride, args.workers) < 1 or args.first < 0:
        p.error("Use positive counts and stride, and a nonnegative first layout")
    seeds = [args.first + i*args.stride for i in range(args.count)]
    root = args.root.resolve()
    bc, output = (root / args.bc).resolve(), (root / args.output).resolve()
    signature = digest(bc)
    _, meta = policy.load_actor(bc, task="stack")
    if meta["stage"] != "metric_stack_physical_bc":
        p.error("Expected the frozen Stack placement BC")
    selected = selection_sha = None
    if args.from_selection is None:
        check_tuning_seeds(seeds)
        names, mode = tuple(BIASES_MM), "tune"
    else:
        origin = (root / args.from_selection).resolve()
        if origin == output:
            p.error("Use a separate output for frozen evaluation")
        selected, selection_sha = load_selection(origin, signature, seeds)
        names, mode = tuple(dict.fromkeys(("zero", selected["name"]))), "frozen_evaluation"
    fitted, domains, _ = excluded_layouts(root, bc, meta)
    if any(s in fitted or any(first <= s < first+span for first, span in domains) for s in seeds):
        p.error("Requested layouts overlap recorded BC, prefix, or perception fitting and validation data")
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(format="stack_bc_fixed_world_bias_v1", mode=mode, bc_sha256=signature, seeds=seeds,
                    names=list(names), candidate_biases_mm={k: list(v) for k, v in BIASES_MM.items()},
                    world_step_limit_mm=policy.STEP_M*1000, noise_rad=DEFAULT_ACTION_NOISE_STD_RAD, device=args.device,
                    rule=RULE, selection_sha256=selection_sha, source_sha256=digest(__file__),
                    episode_source_sha256=digest(outcome_probe.__file__),
                    dependencies={k: meta.get(k+"_sha256") for k in ("prefix", "vision", "alignment")})
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != protocol:
        p.error("The output already contains a different fixed-bias protocol")
    write_json(manifest, protocol)
    layouts = stream_layouts(output, seeds, (root, bc, signature, names, args.device), args.workers)
    groups = summarize(layouts, names)
    report = dict(mode=mode, groups=groups, selection_source_sha256=selection_sha)
    unmatched = any(g["unmatched"] for g in groups.values())
    if mode == "tune" and not unmatched:
        scores = {name: group["successes"] for name, group in groups.items()}
        best = winner(scores)
        selected = dict(format=SELECTION_FORMAT, bc_sha256=signature, rule=RULE, candidate_order=list(BIASES_MM),
                        candidate_biases_mm=protocol["candidate_biases_mm"], name=best, bias_mm=list(BIASES_MM[best]),
                        tuning_successes=scores, tuning_seeds=seeds, tuning_protocol_sha256=digest(manifest),
                        tuning_layouts_sha256=digest(output / "layouts.jsonl"))
    report["selected"] = selected["name"] if selected else None
    report["selection_valid"] = not unmatched
    write_json(output / "summary.json", report)
    if selected:
        write_json(output / "selection.json", selected)
    print(json.dumps(report), flush=True)
    if unmatched:
        raise RuntimeError("Unmatched physical prefixes are recorded in summary.json")


if __name__ == "__main__":
    main()
