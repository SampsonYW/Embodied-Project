"""Run one frozen actor on a fixed, full-strength development set during training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import gettempdir

from filelock import FileLock
import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import evaluate as contact, feedback, policy as contact_policy
from embodied_project.strategies.metric_contact.stack_place_probe import compare_prefix
from embodied_project.strategies.metric_stack import evaluate as stack, policy as stack_policy
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import PROJECT_ROOT, write_json


FORMAT = "outcome_strong_monitor_v1"
BC_STAGE = {"lift":"metric_physical_bc", "sort":"metric_physical_bc", "stack":"metric_stack_physical_bc"}


def prepare(root, task, bc, actor, seeds):
    module = stack_policy if task == "stack" else contact_policy
    base, meta = module.load_actor(bc, task=task, device="cpu")
    if meta["stage"] != BC_STAGE[task]:
        raise ValueError("Expected the task's original supervised BC checkpoint")
    bc_sha, artifact_sha = digest(bc), digest(actor)
    is_bc = artifact_sha == bc_sha
    model, saved = (base,meta) if is_bc else module.load_actor(actor,task=task,device="cpu")
    source_keys = stack.FINGERPRINT_KEYS if task == "stack" else ("vision_sha256","planner_sha256","camera_stride")
    if (not is_bc and saved["stage"] != "outcome_rloo" or any(saved[k] != meta[k] for k in source_keys) or
            not feedback.same_recorded_controls(meta,saved)):
        raise ValueError("The checkpoint and BC have different training stages, frozen sources or stage controls")
    if not is_bc:
        parent_sha = bc_sha
        config_path = actor.parent/"config.json"
        if config_path.is_file():
            cfg = json.loads(config_path.read_bytes())
            if (cfg.get("algorithm") != "outcome_rloo" or cfg.get("task") != task or cfg.get("source_bc_sha256") != bc_sha
                    or cfg.get("action_contract") != meta["format"] or any(cfg.get(k) != meta[k] for k in source_keys)
                    or not feedback.same_recorded_controls(meta,cfg)):
                raise ValueError("Checkpoint training receipt disagrees with the monitoring BC")
            parent_sha = cfg.get("initial_actor_sha256",bc_sha)
            domains = [*cfg.get("training_seed_domains",[]),(cfg["seed_start"],cfg["seed_span"])]
            if any(lo <= s < lo+span for lo,span in domains for s in seeds):
                raise ValueError("Development monitoring layouts overlap the online training domain")
        if saved.get("parent_sha256") != parent_sha:
            raise ValueError("The checkpoint parent does not match the original BC or its continued training receipt")
    if task == "stack":
        for name in ("prefix","vision","alignment"):
            stack_policy.source_path(root,meta,name)
    elif digest(root/f"configs/policies/{task}.json") != meta["planner_sha256"]:
        raise ValueError("Current coarse planner differs from the monitoring BC")
    active = feedback.settings(task,meta.get("feedback"),precision=task=="stack")
    pin = feedback.recorded_retry_fingerprint(meta)
    contract = dict(format=FORMAT,task=task,source_bc_sha256=bc_sha,source_bc_weights_sha256=actor_hash(base),
                    sources={k:meta[k] for k in source_keys},feedback=active,retry_monitor_sha256=pin,
                    seeds=seeds,strength=1.,action_noise_std_rad=.003,deterministic=True,fresh_scene_per_candidate=True)
    record = dict(label="bc" if is_bc else "checkpoint",path=str(actor),stage=saved["stage"],sha256=artifact_sha,
                  weights_sha256=actor_hash(model),artifact_feedback=active,retry_monitor_sha256=pin)
    return meta,record,contract


def _initialize(root, task, meta, record, device):
    global _pair, _task
    _task = task
    if task == "stack":
        _pair = stack.Paired(root,meta,[record],device,.003)
    else:
        _pair = contact.FrozenPair(root,meta,[record],device)


def _one(seed):
    rows = _pair.run(seed,include_pair_evidence=True) if _task == "stack" else _pair.run(seed)
    return rows[0]


def _validate_row(row, seed, stage, weights):
    if (row["seed"] != seed or row["strength"] != 1. or row["stage"] != stage or row["weights_sha256"] != weights
            or row["partial"] or row["stochastic"] or row["steps"] < 1 or type(row["success"]) is not bool
            or not row["condition"].get("sha256")):
        raise ValueError(f"Incomplete or mismatched frozen physical result on seed {seed}")


def compare_condition(reference, row, task):
    first, actual = reference["condition"], row["condition"]
    if first["sha256"] != actual["sha256"] or first["actuator_seed"] != actual["actuator_seed"]:
        raise ValueError(f"Unmatched physical conditions on seed {row['seed']}")
    for field in ("cubes","joints"):
        np.testing.assert_allclose(first[field],actual[field],atol=1e-6,rtol=0)
    if task == "stack":
        matched = compare_prefix(reference["prefix"],row["prefix"])
        if not matched["matched"]:
            raise ValueError(f"Unmatched frozen Stack grasp prefix on seed {row['seed']}: {matched}")
        row["matched_prefix_vs_bc"] = matched


def differences(rows, baseline, is_bc):
    if is_bc and baseline is None:
        baseline = rows
    if baseline is None:
        return dict(gained_over_bc=None,lost_from_bc=None,delta_over_bc=None)
    gains = [r["seed"] for r,b in zip(rows,baseline,strict=True) if r["success"] and not b["success"]]
    losses = [r["seed"] for r,b in zip(rows,baseline,strict=True) if b["success"] and not r["success"]]
    return dict(gained_over_bc=gains,lost_from_bc=losses,delta_over_bc=(len(gains)-len(losses))/len(rows))


def read_report(path, contract, record, reference_sha, baseline=None):
    saved = json.loads(path.read_bytes())
    log = path.with_suffix(".jsonl")
    if (any(saved.get(k) != v for k,v in contract.items()) or saved["actor_sha256"] != record["sha256"]
            or saved["weights_sha256"] != record["weights_sha256"] or saved["stage"] != record["stage"]
            or saved.get("reference_sha256") != reference_sha or saved["episodes_sha256"] != digest(log)):
        raise ValueError(f"Incompatible monitoring report, actor, reference or rows at {path}")
    with log.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    for seed,row in zip(contract["seeds"],rows,strict=True):
        _validate_row(row,seed,record["stage"],record["weights_sha256"])
    if baseline is not None:
        for previous,row in zip(baseline,rows,strict=True):
            compare_condition(previous,row,contract["task"])
    wins = sum(r["success"] for r in rows)
    expected = differences(rows,baseline,record["sha256"] == contract["source_bc_sha256"])
    if (saved["layouts"] != len(rows) or saved["successes"] != wins or saved["rate"] != wins/len(rows)
            or saved["overall"] != summarize(contract["task"],rows) or any(saved.get(k) != v for k,v in expected.items())):
        raise ValueError(f"Monitoring scores disagree with the saved physical episodes at {path}")
    return rows


def summarize(task, rows):
    result = stack.rates(rows) if task == "stack" else contact.episode_counts(rows,task)
    if task == "stack":
        result["median_final_xy_error_mm"] = float(np.median([r["final_xy_m"] for r in rows])*1000)
        result["median_final_abs_surface_gap_mm"] = float(np.median([abs(r["final_gap_m"]) for r in rows])*1000)
    elif task == "lift":
        result["median_peak_bottom_mm"] = float(np.median([r["peak_red_m"] for r in rows])*1000)
    return result


def run(args):
    torch.set_num_threads(1)
    root = args.root.resolve()
    bc,actor,out = [(root/p).resolve() for p in (args.bc,args.actor,args.output)]
    if args.first < 0 or min(args.count,args.workers) < 1 or out.suffix != ".json":
        raise ValueError("Use nonnegative layout seeds, positive counts and workers, and a .json output file")
    seeds = contact.layout_seeds(args.first,args.count,strong_only=True)
    meta,record,contract = prepare(root,args.task,bc,actor,seeds)
    baseline,reference_sha = None,None
    if args.reference is not None:
        ref = (root/args.reference).resolve()
        if ref == out:
            raise ValueError("The monitoring output and its BC reference must be separate files")
        baseline = read_report(ref,contract,dict(sha256=contract["source_bc_sha256"],
                     weights_sha256=contract["source_bc_weights_sha256"],stage=BC_STAGE[args.task]),None)
        reference_sha = digest(ref)
    out.parent.mkdir(parents=True,exist_ok=True)
    lock = sha256(os.path.normcase(str(out)).encode()).hexdigest()
    with FileLock(str(Path(gettempdir())/f"embodied-monitor-{lock}.lock")):
        if out.is_file():
            read_report(out,contract,record,reference_sha,baseline)
            return out
        setup = (root,args.task,meta,record,args.device)
        log = out.with_suffix(".jsonl")
        rows = []
        with log.open("w",encoding="utf-8") as stream:
            def consume(iterator):
                for i,row in enumerate(iterator):
                    _validate_row(row,seeds[i],record["stage"],record["weights_sha256"])
                    if baseline is not None:
                        compare_condition(baseline[i],row,args.task)
                    rows.append(row)
                    print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            if args.workers == 1:
                _initialize(*setup)
                consume(map(_one,seeds))
            else:
                with ProcessPoolExecutor(args.workers,mp_context=get_context("spawn"),initializer=_initialize,initargs=setup) as pool:
                    consume(pool.map(_one,seeds))
        if len(rows) != len(seeds):
            raise ValueError("A monitored layout is missing")
        result = summarize(args.task,rows)
        paired = differences(rows,baseline,record["sha256"] == contract["source_bc_sha256"])
        write_json(out,dict(contract,stage=record["stage"],actor_sha256=record["sha256"],weights_sha256=record["weights_sha256"],
            layouts=len(rows),successes=result["successes"],rate=result["rate"],overall=result,
            **paired,reference_sha256=reference_sha,episodes_sha256=digest(log)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=tuple(BC_STAGE),required=True)
    p.add_argument("--bc",type=Path,required=True)
    p.add_argument("--actor",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True,help="Final JSON report with an adjacent .jsonl physical episode file")
    p.add_argument("--reference",type=Path,help="Completed BC monitor JSON for exactly the same seeds and conditions")
    p.add_argument("--first",type=int,required=True)
    p.add_argument("--count",type=int,default=36)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    print(run(p.parse_args(argv)),flush=True)


if __name__ == "__main__":
    main()
