"""Query a physics teacher on the visited states of a mixed student/teacher rollout."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.hybrid.movement import SHAPE, load_movement, policy_for
from embodied_project.strategies.hybrid.rollouts import carried_arms
from embodied_project.strategies.hybrid.sim_teacher import ALIGNMENT_METHOD, CartesianTeacher
from embodied_project.strategies.hybrid.training import trial
from embodied_project.workspace import PROJECT_ROOT, write_json
from .model import SKILLS, encode_action
from .policy import load_policy


PICK_PROBABILITY = (.30, .55, .78, .95)
PLACE_PROBABILITY = (.45, .65, .85, .40)
PICK_TAKEOVER = (2, 5, 9, 15, 24)
PLACE_TAKEOVER = (2, 4, 8, 12, 17)
ROUTES = ("mixed_verified", "rescued_prefix", "expert_recovery")


class MixedContact:
    def __init__(self, student, teacher, seed, index, takeover):
        self.student, self.teacher = student, teacher
        self.student.reset()
        self.planner = student.planner
        stratum = (index // 3) % len(PICK_PROBABILITY)
        self.p = {"pick": PICK_PROBABILITY[stratum], "place": PLACE_PROBABILITY[stratum]}
        self.takeover = takeover
        # Intervention timing never depends on how many RNG calls a separate run made.
        self.coins = np.random.default_rng(np.random.SeedSequence([seed, 71429])).random((2, 2, 256))
        self.records = {}
        self.previous = {}

    @property
    def required_cameras(self):
        return tuple(dict.fromkeys((*self.student.required_cameras, *self.teacher.required_cameras)))

    @property
    def diagnostics(self):
        return self.student.diagnostics

    @torch.inference_mode()
    def __call__(self, obs):
        teacher_phase = self.teacher.planner.motion_phase
        decision = self.student.prepare(obs)
        if decision is not None and (not teacher_phase or teacher_phase[:2] != (decision.arm, decision.phase)):
            # A rejected/unreachable teacher plan has no label for this state. The student
            # still executes through its normal interface; the episode records this gap.
            self.teacher(obs)
            return self.student.act(obs)
        teacher_command = self.teacher(obs)
        if decision is None:
            return self.student.act(obs)
        arm, skill, tick = decision.arm, decision.skill, decision.tick
        key = (arm, skill)
        measured = decision.measured
        label = encode_action(measured, teacher_command[ARM_INDEX[arm]])
        device = next(self.student.actor.parameters()).device
        predicted = self.student.actor(torch.as_tensor(decision.window[None], device=device))[0].cpu().numpy()
        past = np.zeros(6, np.float32) if tick == 0 else self.student.last_action
        if not np.array_equal(decision.window[-1, 34:40], past):
            raise RuntimeError("DAgger input differs from the actual preceding motor command")
        forced = key in self.takeover and tick >= self.takeover[key]
        choose_teacher = forced or self.coins[ARM_INDEX[arm], SKILLS.index(skill), tick] < self.p[skill]
        command = self.student.act(obs, label if choose_teacher else predicted)
        issued = self.student.last_action.copy()
        # The placement servo predicts motion relative to the command actually sent.
        # Its recommended counterfactual command was never applied on student steps.
        if skill == "place" and arm in self.teacher.last_place_command:
            self.teacher.last_place_command[arm] = command[ARM_INDEX[arm]].copy()
        self.records.setdefault(key, []).append((decision.window.copy(), label, issued, predicted,
                                                tick, decision.phase, bool(choose_teacher)))
        return command


def _init(root, student_path, reference, device, stop_path):
    global _root, _student, _reference, _device, _stop
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _root, _reference, _device, _stop = root, reference, device, stop_path
    _student = load_policy(root, student_path, task=reference["task"], device=device)


def _roll(seed, index, takeover):
    actor = policy_for(_root, dict(_reference, weights=np.zeros(SHAPE, np.float32)), _device)
    task = _reference["task"]
    teacher = CartesianTeacher(actor, task, teach_pick=True, teach_place=task != "lift")
    mixed = MixedContact(_student, teacher, seed, index, takeover)
    row = trial(task, mixed, seed, .003, _stop.is_file, on_reset=teacher.bind)
    if row is None:
        raise InterruptedError("DAgger collection stopped")
    held = teacher.picked.intersection(carried_arms(task, row))
    qualified = {k for k in mixed.records if k[0] in held and (k[1] == "pick" or row["success"])}
    return mixed.records, qualified, dict(row, probability=mixed.p,
        qualified=[list(k) for k in sorted(qualified)])


def _layout(item):
    split, index, seed = item
    baseline, qualified, outcome = _roll(seed, index, {})
    selected = [(key, ROUTES[0], r) for key in sorted(qualified) for r in baseline[key]]
    missing = set(baseline).difference(qualified)
    report = dict(split=split, seed=seed, mixed=outcome, rescue=None)
    if missing:
        group = (index // 3 + index % 3) % len(PICK_TAKEOVER)
        takeover = {key: (PICK_TAKEOVER if key[1] == "pick" else PLACE_TAKEOVER)[group] for key in missing}
        rescued, recovered, result = _roll(seed, index, takeover)
        report["rescue"] = dict(result, takeover={f"{a}_{s}":t for (a,s),t in takeover.items()})
        for key in sorted(missing.intersection(recovered)):
            cut = takeover[key]
            # Store the actual rescued run's state and history (physics may differ
            # slightly after reset). Its mixed prefix was physically recovered in this run.
            selected.extend((key, ROUTES[1] if r[4] <= cut else ROUTES[2], r) for r in rescued[key])
    report["retained"] = dict(Counter(route for _,route,_ in selected))
    return report, selected


def collect(root, student_path, reference_path, output, *, train_start=739200, train_count=96,
            validation_start=939200, validation_count=18, workers=4, device="cpu"):
    root = Path(root).resolve()
    student_path, reference_path, output = (root/p for p in (student_path, reference_path, output))
    if min(train_count, validation_count, workers) < 1:
        raise ValueError("Both splits and the worker pool must be nonempty")
    splits = {"train": list(range(train_start,train_start+train_count)),
              "validation": list(range(validation_start,validation_start+validation_count))}
    if set(splits["train"]) & set(splits["validation"]):
        raise ValueError("DAgger training and validation layouts overlap")
    from .model import load_actor
    _, meta = load_actor(student_path)
    reference = load_movement(reference_path,meta["task"])
    if (reference["sources"]["vision"]["sha256"] != meta["vision_sha256"]
            or reference["sources"]["planner"]["sha256"] != meta["planner_sha256"]):
        raise ValueError("DAgger student and teacher must use the same frozen RGB detector and planner")
    output.mkdir(parents=True,exist_ok=False)
    receipt = dict(task=meta["task"], camera_stride=meta["camera_stride"], noise_std_rad=.003,
        vision_sha256=meta["vision_sha256"], planner_sha256=meta["planner_sha256"], student_sha256=digest(student_path),
        teacher_reference_sha256=digest(reference_path), teacher_method=ALIGNMENT_METHOD,
        action="all six normalized joint deltas from the current measurement", input_previous="issued motor command",
        splits=splits, routes=list(ROUTES), pick_teacher_probabilities=PICK_PROBABILITY,
        place_teacher_probabilities=PLACE_PROBABILITY, pick_rescue_ticks=PICK_TAKEOVER, place_rescue_ticks=PLACE_TAKEOVER)
    write_json(output/"protocol.json",receipt)
    jobs=[(split, i, s) for split,seeds in splits.items() for i,s in enumerate(seeds)]
    arrays={split:[] for split in splits}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init,
             initargs=(root,student_path,reference,device,output/"stop.request")) as pool:
        with (output/"episodes.jsonl").open("x",encoding="utf8") as trace:
            for outcome, selected in pool.map(_layout,jobs, chunksize=1):
                print(json.dumps(outcome), file=trace, flush=True)
                for (arm,skill), route, record in selected:
                    arrays[outcome["split"]].append((*record,outcome["seed"],ARM_INDEX[arm],SKILLS.index(skill),
                                                     ROUTES.index(route)))
    payload = {}
    names = ("windows","actions","issued","student_actions","ticks","phases","teacher_executed",
             "seeds","arms","skills","routes")
    receipt["samples"]={}
    for split,prefix in (("train",""),("validation","val_")):
        rows=arrays[split]
        if not rows:
            raise ValueError(f"No physically qualified DAgger examples in {split}")
        packed={name:np.stack(values) for name,values in zip(names,zip(*rows),strict=True)}
        payload.update({prefix+k:v for k,v in packed.items()})
        receipt["samples"][split] = dict(ticks=len(rows), layouts=len(np.unique(packed["seeds"])),
            student_executed=int((~packed["teacher_executed"]).sum()),
            per_skill={k:int((packed["skills"]==i).sum()) for i,k in enumerate(SKILLS)},
            per_route={k:int((packed["routes"]==i).sum()) for i,k in enumerate(ROUTES)})
    write_json(output/"collection.json",receipt)
    archive=output/"aggregated.npz"
    np.savez_compressed(archive, **payload, task=meta["task"], camera_stride=meta["camera_stride"],
        vision_sha256=meta["vision_sha256"], collection_sha256=digest(output/"collection.json"))
    return archive


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--train-start",type=int,default=739200)
    parser.add_argument("--train-count",type=int,default=96)
    parser.add_argument("--validation-start",type=int,default=939200)
    parser.add_argument("--validation-count",type=int,default=18)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    print(collect(PROJECT_ROOT,args.student,args.reference,args.output,train_start=args.train_start,
        train_count=args.train_count,validation_start=args.validation_start,validation_count=args.validation_count,
        workers=args.workers,device=args.device))
