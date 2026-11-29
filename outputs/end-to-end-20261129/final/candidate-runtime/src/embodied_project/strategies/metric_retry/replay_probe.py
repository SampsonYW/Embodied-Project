"""Apply the frozen early-lift check to recorded RGB and measured joints, without a simulator."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from embodied_project.conventions import ARM_INDEX, JOINT_NAMES
from embodied_project.controllers.demonstrations import DEMOS
from embodied_project.data.trajectory import Trajectory
from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.strategies.metric_contact.vision import MetricSensor
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import TASKS, visual_lift


def clock(task,controller):
    if task=="lift" and controller=="tabletop_residual":
        return 24+22+20,26
    if controller in ("scripted","tabletop_residual") and task in TASKS:
        phases=DEMOS[task].phases
        return sum(p[-1] for p in phases[:3]),phases[3][-1]
    raise ValueError(f"No independently known phase clock for {task}/{controller}")


def replay_observation(path,expected_time,q):
    with np.load(path,allow_pickle=False) as archive:
        if abs(float(archive["time_s"])-expected_time)>1e-5:
            raise ValueError("Archival camera and joint clocks differ")
        images={}
        for camera in ("front","right_wrist"):
            with Image.open(BytesIO(archive[camera].tobytes())) as image:
                images[camera]=np.asarray(image.convert("RGB"))
    joints=np.zeros((2,6),np.float32)
    joints[ARM_INDEX["right"]]=q
    return dict(joint_position=joints,images=images)


def probe(sensor,run,episode):
    task=sensor.task
    begin,duration=clock(task,episode["controller"])
    trajectory=Trajectory.load(run/episode["trajectory"])
    meta=trajectory.metadata
    if (meta["task"]!=task or meta["seed"]!=episode["seed"] or meta["unit"]!="rad" or
            meta["joints"]!=[joint+".pos" for joint in JOINT_NAMES] or len(trajectory.times)!=episode["steps"]+1):
        raise ValueError("Archival joint order, task, seed or clock differs")
    guard=visual_lift.evidence_for()
    checks=[]
    trigger=None
    # A terminal observation is never presented to the acting policy. Match that clock.
    for step in range(begin,min(begin+duration,episode["steps"])):
        tick=step-begin
        if not guard.samples(tick,duration):
            continue
        observation=replay_observation(run/episode["replay"]["path"]/f"step-{step:07d}.npz",
                                       trajectory.times[step],trajectory.states[step])
        confirmed,row=guard.observe(sensor,observation,tick,ARM_INDEX["right"])
        checks.append(row)
        if confirmed:
            trigger=tick
            break
    # Physical truth enters only retrospective labels, after all frozen guard decisions.
    red=trajectory.paths["red"][begin:begin+duration+1,2]
    if len(red)==0:
        label="unobserved"
    elif episode["metrics"]["success"] or (len(red)>=3 and np.min(red[-3:])-np.sqrt(3)*CUBE_HALF_SIZE_M>=.04):
        label="elevated_or_course_success"
    elif len(red)==duration+1 and np.max(red)-CUBE_HALF_SIZE_M<=.005:
        label="stayed_on_table"
    else:
        label="ambiguous"
    return dict(seed=episode["seed"],run=str(run),task=task,controller=episode["controller"],
                course_success=bool(episode["metrics"]["success"]),phase_start=begin,phase_ticks=duration,
                checks=checks,trigger_tick=trigger,geometric_outcome=label,
                measured_max_cube_center_z_m=float(np.max(red)) if len(red) else None)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=PROJECT_ROOT)
    parser.add_argument("--task",choices=TASKS,required=True)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--run",action="append",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args(argv)
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    sensor=MetricSensor(a.root,a.bundle,"cpu")
    if sensor.task!=a.task:
        raise ValueError("Task and frozen sensor differ")
    rows=[]
    seen=set()
    for run in a.run:
        for line in (run/"episodes.jsonl").read_bytes().splitlines():
            episode=json.loads(line)
            if (episode["task"]!=a.task or episode["seed"] in seen or episode["status"] not in ("success","failure")
                    or not episode.get("trajectory") or not episode.get("replay")):
                continue
            rows.append(probe(sensor,run,episode))
            seen.add(episode["seed"])
    if not rows:
        raise ValueError("No matching complete archived episode with joints and RGB")
    counts=Counter(row["geometric_outcome"] for row in rows)
    triggers=Counter(row["geometric_outcome"] for row in rows if row["trigger_tick"] is not None)
    report=dict(task=a.task,visual_rule=visual_lift.contract(),rule_sha256=visual_lift.fingerprint(),
                vision_sha256=sensor.bundle_sha256,vision_checkpoint_sha256=sensor.checkpoint_sha256,
                outcome_counts=dict(counts),trigger_counts={k:triggers[k] for k in counts},episodes=rows)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    write_json(a.output,report)
    print(json.dumps({k:report[k] for k in ("task","outcome_counts","trigger_counts")}))


if __name__=="__main__":
    main()
