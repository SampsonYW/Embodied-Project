"""Supervise the same local commands on physically verified simulation trajectories."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json

import cv2
import numpy as np

from embodied_project.policy.artifacts import digest
from embodied_project.workspace import write_json
from .demonstrations import regression
from .movement import PHASES, load_movement, policy_for
from .rollouts import carried_arms
from .sim_teacher import ALIGNMENT_METHOD, CartesianTeacher
from .training import trial


def collect(job):
    root, base, device, seed, noise, variant, stop = job
    cv2.setNumThreads(1)
    task = base["task"]
    weights = np.zeros_like(base["weights"], dtype=np.float32)
    if variant == "imitation_pick_cartesian_place":
        weights[:3] = base["weights"][:3]
    actor = policy_for(root, dict(base,weights=weights), device)
    teacher = CartesianTeacher(actor, task, teach_pick=variant == "cartesian",
                               teach_place=variant != "planner_control")
    row = trial(task, teacher, seed, noise, stop.is_file, on_reset=teacher.bind)
    if row is None:
        raise InterruptedError("Simulation demonstration collection stopped")
    groups = {}
    verified = teacher.picked.intersection(carried_arms(task, row))
    for arm, phase, x, y in teacher.records:
        # Lowering and release require the full settled-course outcome. Even if the
        # whole episode succeeds, never label a pick without a verified two-jaw lift.
        if arm in verified and (phase in (1,2,3) or row["success"]):
            groups.setdefault((arm,phase), []).append((phase,x,y))
    report = dict(row, variant=variant, pinched_lifts=sorted(verified),
                  qualified=[f"{arm}:{phase}" for arm,phase in groups])
    return report, groups


def adapt(root, initial, directory, *, task, device, workers, noise, seeds, stop_file, prior_strength):
    directory.mkdir(parents=True,exist_ok=False)
    base = load_movement(initial,task)
    raw = np.asarray(base["weights"],dtype=np.float32)
    # A control supplies no labels. Alternate upstream picks reach different held states.
    variants = ("planner_control","cartesian")
    if task != "lift":
        variants += ("planner_pick_cartesian_place","imitation_pick_cartesian_place")
    jobs = [(root,base,device,s,noise,v,stop_file) for s in seeds for v in variants]
    examples = []
    visits = {}
    totals = {variant: {"episodes": 0, "successes": 0, "pinched_lifts": 0} for variant in variants}
    pool = ProcessPoolExecutor(workers,mp_context=get_context("spawn")) if workers>1 else None
    try:
        results = pool.map(collect,jobs) if pool else map(collect,jobs)
        with (directory/"trajectories.jsonl").open("x",encoding="utf-8") as trace:
            for row, groups in results:
                print(json.dumps(row),file=trace,flush=True)
                total = totals[row["variant"]]
                total["episodes"] += 1
                total["successes"] += int(row["success"])
                total["pinched_lifts"] += len(row["pinched_lifts"])
                for (arm, phase), group in groups.items():
                    visits.setdefault((row["seed"], arm, phase), []).append(group)
    finally:
        if pool:
            pool.shutdown(wait=True,cancel_futures=True)
    # Each successful scene/arm/phase has equal total weight, even when reached by
    # multiple upstream policies or demonstrated for different numbers of time steps.
    for groups in visits.values():
        for group in groups:
            examples.extend((*record, 1. / (len(groups) * len(group))) for record in group)
    weights = regression(examples,prior_strength,prior=raw)
    counts = {str(i):sum(r[0]==i for r in examples) for i in PHASES}
    layouts = {str(i):len({s for s, _, p in visits if p == i}) for i in PHASES}
    nonzero = {str(i):sum(r[0] == i and np.max(np.abs(r[2])) > 1e-5 for r in examples)
               for i in PHASES}
    out = directory/"aligned.json"
    write_json(out,dict(base,stage="sim_imitation",alignment_method=ALIGNMENT_METHOD,
                        parent_sha256=digest(initial),weights=weights.tolist()))
    write_json(directory/"alignment.json",dict(training_seeds=list(seeds),teacher_variants=variants,
        alignment_method=ALIGNMENT_METHOD, teacher_outcomes=totals, independent_layouts=layouts,
        fit_samples=counts, nonzero_labels={k:int(v) for k,v in nonzero.items()},
        prior_strength=prior_strength,action_noise_std_rad=noise,
        initial_sha256=digest(initial),aligned_sha256=digest(out)))
    return out
