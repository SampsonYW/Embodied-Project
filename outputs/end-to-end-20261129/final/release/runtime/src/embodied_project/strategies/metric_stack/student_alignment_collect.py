"""Record exact on-policy Stack RGB/q exposures, alignment-head inputs and physical labels."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing,contextmanager
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import IMAGE_HW, rgb_views
from embodied_project.strategies.grasp_vision.collect import write_shard
from embodied_project.strategies.grasp_vision.model import GRID_HW
from embodied_project.strategies.metric_contact.stack_alignment_data import geometry_labels
from embodied_project.strategies.metric_contact.stack_alignment_vision import AUX_SIZE, GRID_CHANNELS, Inputs
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import policy
from .sampler import RIGHT, StackSampler


FORMAT = "stack_student_alignment_exposures_v2"
SHAPES = dict(front_rgb=(np.uint8,(3,*IMAGE_HW)),wrist_rgb=(np.uint8,(3,*IMAGE_HW)),q=(np.float32,(6,)),
    head_front=(np.float16,(GRID_CHANNELS,*GRID_HW)),head_wrist=(np.float16,(GRID_CHANNELS,*GRID_HW)),
    head_aux=(np.float32,(AUX_SIZE,)),head_base=(np.float32,(3,)),old_xyz=(np.float32,(3,)),
    old_ready_probability=(np.float32,()),target=(np.float32,(3,)),ready=(np.uint8,()),
    phase=(np.int8,()),tick=(np.int32,()),step=(np.int32,()),policy_clock=(np.int32,()),decision=(np.bool_,()))


def layout_seeds(start,count,conditions="observation-only"):
    if start < 0 or start%3 or count < 1:
        raise ValueError("Use a nonnegative start divisible by three and positive count")
    return [start+3*i+(2 if i%4!=3 else 0 if conditions=="observation-only" else (i//4)%2) for i in range(count)]


class CapturedHead:
    def __init__(self):
        self.exposure=None

    def __call__(self, module, args, output):
        if self.exposure is not None or len(args)!=1 or not isinstance(args[0],Inputs):
            raise RuntimeError("Expected exactly one alignment head invocation per actual camera exposure")
        inputs=args[0]
        if any(x.shape[0]!=1 or x.dtype!=dtype for x,dtype in zip(inputs,(torch.float16,torch.float16,torch.float32,torch.float32),strict=True)):
            raise ValueError("Unexpected deployment alignment observation batch or dtype")
        self.exposure={"head_"+key:value[0].detach().cpu().numpy().copy() for key,value in zip(Inputs._fields,inputs,strict=True)}
        pos,logit=output
        self.exposure.update(old_xyz=pos[0].detach().cpu().numpy().copy(),old_ready_probability=float(logit[0].sigmoid()))

    def pop(self):
        value,self.exposure=self.exposure,None
        return value


@contextmanager
def watch_observer(active):
    observer=active.observer
    original=observer.observe
    captured=CapturedHead()

    def observed(front,wrist,q,phase,tick,step=None):
        # These values may change later in the same action, for example when a grasp retry resets the observer.
        mode=active.mode
        release_step=active.release_step
        sense=original(front,wrist,q,phase,tick,step=step)
        row=captured.exposure
        if row is None or "source_call" in row or step is None:
            raise RuntimeError("A real observer call has no unique live forward result or policy timestamp")
        if phase==7 and (mode!="release" or tick!=release_step):
            raise RuntimeError(f"Opening exposure requested in {mode}, observer tick {tick}, release tick {release_step}")
        row["source_call"]=(front,wrist,np.asarray(q).copy(),int(phase),int(tick),int(step),mode)
        return sense

    with observer.head.register_forward_hook(captured):
        observer.observe=observed
        try:
            yield captured
        finally:
            observer.observe=original


def pack(rows):
    arrays={}
    for key,(dtype,shape) in SHAPES.items():
        arrays[key]=np.asarray([r[key] for r in rows],dtype=dtype).reshape(-1,*shape)
    return arrays


@torch.inference_mode()
def record_scene(sampler,seed):
    case,physics,state,metrics=sampler.reset(seed)
    active,sim=sampler.policy,sampler.env.unwrapped
    rows=[]
    count_decisions=0
    with watch_observer(active) as captured:
        for step in range(sim.max_episode_steps):
            obs=sampler.observation(state,case)
            command=active(obs)
            exposure=captured.pop()
            has_decision=active.last_decision is not None
            count_decisions+=int(has_decision)
            if exposure is not None:
                front,wrist,q,phase,tick,clock,mode=exposure.pop("source_call")
                current=obs["images"]
                if (not np.array_equal(q,obs["joint_position"][RIGHT]) or front is not current["front"]
                        or wrist is not current["right_wrist"] or (rows and step<=rows[-1]["step"])):
                    raise RuntimeError(f"Observer used a different exposure than physical step {step} on seed {seed}, phase {phase}, mode {mode}")
                front,wrist=rgb_views(("front","right_wrist"),current)
                # No step has been taken since these two images and encoders were exposed.
                target,ready=geometry_labels(sim)
                exposure.update(front_rgb=front,wrist_rgb=wrist,q=q,target=target,ready=ready,phase=phase,tick=tick,
                                step=step,policy_clock=clock,decision=has_decision)
                rows.append(exposure)
            elif has_decision:
                raise RuntimeError("A Stack actor decision did not use fresh alignment RGB")
            state,_,done,limit,metrics=physics.step(command)
            failure=active.diagnostics.get("control_failure")
            if done or limit or failure:
                break
        else:
            raise RuntimeError("Missing complete physical episode")
    receipt=dict(seed=seed,strength=(0.,.55,1.)[seed%3],actuator_seed=case.actuator_seed,
        condition_sha256=sampler.condition["sha256"],steps=step+1,success=bool(metrics["success"]),
        decisions=count_decisions,exposures=len(rows),phases=dict(Counter(str(r["phase"]) for r in rows)),
        modes_release_started=bool(active.release_started),course_timeout=bool(limit),control_failure=failure)
    return pack(rows),receipt


def initialize(root,bc,signature,device,out,conditions):
    global _root,_meta,_weights,_signature,_device,_out,_conditions
    model,_meta=policy.load_actor(bc,task="stack")
    if digest(bc)!=signature or _meta["stage"]!="metric_stack_physical_bc" or not _meta.get("alignment_sha256"):
        raise ValueError("Expected the declared Stack BC with its original frozen alignment head")
    _root,_weights,_signature,_device,_out,_conditions=root,model.state_dict(),signature,device,out,conditions


def collect_one(job):
    split,seed=job
    native=_conditions=="observation-only"
    sampler=StackSampler(_root,_meta,_device,1.,0. if native else .003,0.,None,observation_only=native)
    with closing(sampler.env):
        sampler.actor.load_state_dict(_weights)
        arrays,row=record_scene(sampler,seed)
    row["conditions"]=_conditions
    arrays.update(format=FORMAT,split=split,bc_sha256=_signature,alignment_sha256=_meta["alignment_sha256"],
                  receipt=json.dumps(row,sort_keys=True,allow_nan=False))
    filename=f"{split}/scene-{seed:010d}.npz"
    write_shard(_out/filename,arrays,True)
    row.update(split=split,file=filename,sha256=digest(_out/filename))
    write_json(_out/"receipts"/f"{seed}.json",row)
    return row


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--bc",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train-first",type=int,default=714300000)
    p.add_argument("--val-first",type=int,default=717300000)
    p.add_argument("--train-count",type=int,default=72)
    p.add_argument("--val-count",type=int,default=24)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--conditions",choices=("observation-only","full"),default="observation-only",
                   help="Native course physics with normal/strong cameras, or the legacy full physical perturbations")
    a=p.parse_args(argv)
    root=a.root.resolve()
    bc,out=(root/a.bc).resolve(),(root/a.output).resolve()
    if a.workers<1:
        p.error("workers must be positive")
    seeds={"training":layout_seeds(a.train_first,a.train_count,a.conditions),"validation":layout_seeds(a.val_first,a.val_count,a.conditions)}
    if set(seeds["training"]) & set(seeds["validation"]):
        p.error("Training and validation domains must be disjoint")
    _,meta=policy.load_actor(bc,task="stack")
    if meta["stage"]!="metric_stack_physical_bc" or not meta.get("alignment_sha256"):
        p.error("Expected the original complete Stack precision BC")
    protocol=dict(format=FORMAT,bc_sha256=digest(bc),feedback=meta.get("feedback",{}),
        sources={k:meta[k+"_sha256"] for k in ("prefix","vision","alignment")},retry_monitor_sha256=meta.get("retry_monitor_sha256"),
        noise_rad=0. if a.conditions=="observation-only" else .003,conditions=a.conditions,
        device=a.device,seeds=seeds,producer_sha256=digest(Path(__file__)))
    for path in ("receipts",*seeds):
        (out/path).mkdir(parents=True,exist_ok=True)
    manifest=out/"protocol.json"
    if manifest.exists() and json.loads(manifest.read_bytes())!=protocol:
        raise ValueError("Output belongs to another collection")
    write_json(manifest,protocol)
    jobs,completed=[],[]
    for split,ss in seeds.items():
        for seed in ss:
            record=out/"receipts"/f"{seed}.json"
            if record.is_file():
                row=json.loads(record.read_bytes())
                if row["seed"]!=seed or row["split"]!=split or digest(out/row["file"])!=row["sha256"]:
                    raise ValueError(f"Damaged alignment scene receipt {record}")
                completed.append(row)
            else:
                jobs.append((split,seed))
    pool=None
    setup=(root,bc,protocol["bc_sha256"],a.device,out,a.conditions)
    try:
        if jobs and a.workers>1:
            pool=ProcessPoolExecutor(a.workers,mp_context=get_context("spawn"),initializer=initialize,initargs=setup)
            futures=[pool.submit(collect_one,j) for j in jobs]
            results=(f.result() for f in as_completed(futures))
        elif jobs:
            initialize(*setup)
            results=map(collect_one,jobs)
        else:
            results=()
        with (out/"layouts.jsonl").open("w",encoding="utf-8") as stream:
            for row in completed:
                print(json.dumps(row),file=stream)
            stream.flush()
            for row in results:
                print(json.dumps(row),file=stream,flush=True)
                completed.append(row)
                print(json.dumps(dict(completed=len(completed),total=sum(map(len,seeds.values())),seed=row["seed"],
                                      success=row["success"],decisions=row["decisions"],phases=row["phases"])),flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    summary={}
    for split in seeds:
        rs=[r for r in completed if r["split"]==split]
        phase=Counter()
        for r in rs:
            phase.update(r["phases"])
        summary[split]=dict(layouts=len(rs),zero_decisions=sum(r["decisions"]==0 for r in rs),
            successes=sum(r["success"] for r in rs),exposures=sum(r["exposures"] for r in rs),phases=dict(phase))
    write_json(out/"summary.json",summary)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
