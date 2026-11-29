"""Matched RGB rollouts and physical contact-skill measurements."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic

import cv2
import numpy as np

from .movement import PHASES, correction, policy_for
from .training import HANDOFF_M, trial


def execute(job):
    root, model, device, seed, noise, stop_file, deadline = job
    def stopped():
        return monotonic() >= deadline or stop_file.is_file()
    if stopped():
        return {"seed":seed,"steps":0,"partial":True}
    cv2.setNumThreads(1)
    actor = policy_for(root,model,device)
    reference = model.get("_probe_reference_weights")
    differences = []
    if reference is not None:
        reference = np.asarray(reference, dtype=np.float32)
        changed = np.any(actor.weights != reference, axis=(1, 2))
        def observe(arm, stage, inputs, nominal, command):
            index = PHASES.index(stage)
            if changed[index]:
                original = np.clip(nominal + correction(reference[index], inputs),
                                   actor.contract.lower, actor.contract.upper)
                differences.append(command-original)
        actor.observe_action = observe
    row = trial(model["task"], actor, seed, noise, stopped, record_partial=True)
    if reference is not None:
        delta = np.array(differences)
        row.update(probe_action_count=len(delta),
                   probe_action_rms_rad=float(np.sqrt(np.mean(delta**2))) if len(delta) else 0.,
                   probe_action_max_rad=float(np.max(np.abs(delta))) if len(delta) else 0.)
    return row


class Rollouts:
    def __init__(self, root, device, workers, noise, stop_file):
        self.root, self.device, self.noise, self.stop_file = root, device, noise, stop_file
        self.pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1 else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def run(self, entries, deadline=float("inf")):
        jobs = [(self.root,m,self.device,int(seed),self.noise,self.stop_file,deadline) for m,seed in entries]
        return list(self.pool.map(execute,jobs) if self.pool else map(execute,jobs))


def carried_arms(task, row):
    arms = ("right","left") if task == "sort" else ("right",)
    return [arm for arm in arms if row.get("handoff_held", {}).get(arm, False)]


def skill_scores(task, row, skill):
    """Placement credit exists only for arms that physically carried a cube into transport."""
    arms = ("right","left") if task == "sort" else ("right",)
    carried = row["handoff_m"]
    if skill == "pick":
        # Lift can terminate successfully before the nominal lift leg finishes.
        if task == "lift" and row["success"]:
            return {"right":2.}
        return {a: float(np.clip(carried.get(a,0)/HANDOFF_M,0,1) + (a in carried_arms(task,row)))
                for a in arms}
    eligible = carried_arms(task, row)
    before_release = row.get("placement_sample",{})
    if task == "stack":
        quality = float(row["supported"]) * (1. + np.exp(-row["center_offset_m"]/.006))
        result = {}
        for arm in eligible:
            point = before_release.get(arm)
            alignment = 0. if point is None else np.exp(-np.hypot(point["offset_m"],point["height_gap_m"])/.025)
            result[arm] = float(4*row["success"] + quality + alignment)
        return result
    result = {}
    for arm in eligible:
        point = before_release.get(arm)
        alignment = 0. if point is None else np.exp(-point["outside_target_m"]/.04)
        target = ("red" if arm=="right" else "green")+"_in_target"
        result[arm] = float(3*row["success"] + row[target] + .5*alignment)
    return result


def summarize(task, rows):
    return dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                handoffs=sum(len(carried_arms(task,r)) for r in rows),
                supported=sum(r.get("supported",False) for r in rows),
                mean_return=float(np.mean([r["return"] for r in rows])))


def frozen_check(runner, models, seeds):
    """Alternate variants on each layout; each starts from the same physical reset and noise."""
    pairs = [(name,seed) for seed in seeds for name in models]
    rows = runner.run([(models[name],seed) for name,seed in pairs])
    if any(row.get("partial") for row in rows):
        raise InterruptedError("Contact policy check interrupted")
    return {name:[r for (variant,_),r in zip(pairs,rows,strict=True) if variant==name] for name in models}
