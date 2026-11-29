"""Record physically successful contact demonstrations at the deployed RGB interface."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import rgb_views
from embodied_project.strategies.hybrid.movement import SHAPE, load_movement, policy_for
from embodied_project.strategies.hybrid.rollouts import carried_arms
from embodied_project.strategies.hybrid.sim_teacher import CartesianTeacher
from embodied_project.strategies.hybrid.training import trial
from embodied_project.workspace import PROJECT_ROOT, write_json


class RecordCommands:
    def __init__(self, teacher, actor, stride):
        self.teacher, self.planner = teacher, teacher.planner
        self.actor, self.stride = actor, stride
        self.groups = {}
        self.view = None

    def _skill(self):
        phase = self.planner.motion_phase
        if phase and phase[1] in (1, 2, 3, 5, 6):
            return phase[0], "pick" if phase[1] <= 3 else "place"
        return None

    @property
    def required_cameras(self):
        cameras = self.teacher.required_cameras
        key = self._skill()
        if key and len(self.groups.get(key, [])) % self.stride == 0:
            cameras = (*cameras, "front", key[0]+"_wrist")
        return tuple(dict.fromkeys(cameras))

    @property
    def diagnostics(self):
        return self.teacher.diagnostics

    def __call__(self, obs):
        key = self._skill()
        if key is None:
            return self.teacher(obs)
        arm, _ = key
        group = self.groups.setdefault(key, [])
        if len(group) % self.stride == 0:
            self.view = self.actor.detector.measure(rgb_views(("front", arm+"_wrist"), obs["images"]))
        measured = np.array(obs["joint_position"][ARM_INDEX[arm]], copy=True)
        command = self.teacher(obs)
        group.append((self.view.copy(), measured, np.array(command[ARM_INDEX[arm]], copy=True)))
        return command


def _collect(job):
    root, model, device, stride, seed, stop = job
    cv2.setNumThreads(1)
    task = model["task"]
    actor = policy_for(root, dict(model, weights=np.zeros(SHAPE, np.float32)), device)
    teacher = CartesianTeacher(actor,task,teach_pick=True,teach_place=task!="lift")
    recorder = RecordCommands(teacher, actor, stride)
    row = trial(task, recorder, seed, .003, stop.is_file, on_reset=teacher.bind)
    if row is None:
        raise InterruptedError("Simulation demonstration gathering stopped")
    held = set(carried_arms(task, row)) & teacher.picked
    groups = {k:v for k,v in recorder.groups.items() if k[0] in held and (k[1]=="pick" or row["success"])}
    return row,groups


def collect(root, reference, task, output, device, workers, stride, train_count, validation_count,
            train_start=127000, validation_start=927000):
    output.mkdir(parents=True,exist_ok=False)
    model = load_movement(reference,task)
    splits = {"train":range(train_start,train_start+train_count),
              "validation":range(validation_start,validation_start+validation_count)}
    if set(splits["train"]) & set(splits["validation"]):
        raise ValueError("Simulation demonstration train and validation sets must be disjoint")
    receipt = {"task":task,"camera_stride":stride,"sources":model["sources"],"teacher":"independent_cartesian",
               "reference_sha256":digest(reference),"splits":{}}
    with ProcessPoolExecutor(workers,mp_context=get_context("spawn")) as pool:
        for split,seeds in splits.items():
            jobs = [(root,model,device,stride,s,output/"stop.request") for s in seeds]
            counts = {"rollouts":0, "successes":0, "segments":0}
            with (output/(split+".jsonl")).open("x",encoding="utf8") as trace:
                for row,groups in pool.map(_collect,jobs):
                    print(json.dumps(row),file=trace,flush=True)
                    counts["rollouts"] += 1
                    counts["successes"] += int(row["success"])
                    for (arm,skill),records in groups.items():
                        view,q,u = (np.stack(values) for values in zip(*records,strict=True))
                        path = output/f"{split}-{row['seed']}-{arm}-{skill}.npz"
                        np.savez_compressed(path,objects=view,measured=q,target=u)
                        counts["segments"] += 1
            receipt["splits"][split] = dict(counts,seeds=list(seeds))
            write_json(output/"collection.json",receipt)
    return output


def encode(source, target):
    from .model import encode_action, frame, window
    receipt=json.loads((source/"collection.json").read_bytes())
    arrays = {}
    for split,prefix in (("train",""),("validation","val_")):
        windows,actions=[],[]
        for path in sorted(source.glob(split+"-*.npz")):
            _,_,arm,skill = path.stem.split("-")
            with np.load(path) as data:
                history = []
                previous = np.zeros(6,np.float32)
                for tick,(objects,q,target_q) in enumerate(zip(data["objects"], data["measured"], data["target"],strict=True)):
                    history.append(frame(objects,q,data["measured"][0],previous,receipt["task"],arm,skill,tick))
                    windows.append(window(history[-4:]))
                    previous=encode_action(q,target_q)
                    actions.append(previous)
        if not windows:
            raise ValueError(f"No qualified {split} samples")
        arrays[prefix+"windows"]=np.stack(windows)
        arrays[prefix+"actions"]=np.stack(actions)
    np.savez_compressed(target,**arrays,task=receipt["task"],camera_stride=receipt["camera_stride"],
                        vision_sha256=receipt["sources"]["vision"]["sha256"],
                        collection_sha256=digest(source/"collection.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--task",default="stack")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--camera-stride",type=int,default=2)
    parser.add_argument("--train-layouts",type=int,default=96)
    parser.add_argument("--validation-layouts",type=int,default=12)
    parser.add_argument("--encode",type=Path,help="Create a window/action archive from the existing collection")
    args=parser.parse_args()
    if args.encode:
        encode(args.output,args.encode)
    else:
        if not args.reference:
            parser.error("Supply --reference when collecting")
        collect(PROJECT_ROOT,args.reference,args.task,args.output,args.device,args.workers,args.camera_stride,
                args.train_layouts,args.validation_layouts)
