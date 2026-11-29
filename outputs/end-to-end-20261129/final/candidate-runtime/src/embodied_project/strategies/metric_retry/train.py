"""Fit and calibrate a missed-grasp monitor from existing real simulation exposures, grouped by layout."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.policy.artifacts import digest
from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.metric_contact.vision import MetricSensor
from embodied_project.strategies.neural_contact.sac import _atomic_torch_save
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import TASKS, model


def label_scene(task,contacts,bottom_low,bottom_high,later,course_win,has_final):
    """Use only archived physics as labels. Ambiguous outcomes protect the current grasp."""
    fingers,lo,hi = contacts[later],bottom_low[later],bottom_high[later]
    if (task=="lift" and course_win) or np.any((fingers==2)&(lo>=.015)) or np.any((fingers>=1)&(lo>=.040)):
        return "held_or_course_win"
    if has_final and len(fingers) and np.all(fingers==0) and np.max(hi)<=.008:
        return "clear_miss"
    return "uncertain"


def unpack(path,task,split):
    with np.load(path,allow_pickle=False) as f:
        fmt,source_split = str(f["format"].item()),str(f["split"].item())
        if source_split!=split or fmt not in ("lift_grasp_rgb_supervision_v1","metric_contact_rgb_supervision_v1"):
            raise ValueError(f"Unexpected saved scene format or split in {path}")
        legacy = fmt=="lift_grasp_rgb_supervision_v1"
        if (legacy and task!="lift") or (not legacy and str(f["task"].item())!=task):
            raise ValueError(f"Saved scene task differs at {path}")
        seed_values = np.unique(f["seed"])
        outcome_values = np.unique(f["episode_success"])
        if len(seed_values)!=1 or len(outcome_values)!=1 or outcome_values[0] not in (-1,0,1):
            raise ValueError(f"Expected one complete identifiable trajectory in {path}")
        seed,win = int(seed_values[0]),int(outcome_values[0])
        phase,tick,steps = f["phase"],f["phase_tick"],f["step"]
        row = dict(seed=seed,split=split,strength=(0.,.55,1.)[seed%3],course_success=win,
                   scene_file=path.name,eligible=False,format=fmt)
        if win<0:
            return dict(row,reason="initial_only"),None
        if not np.all(np.diff(steps)>0):
            raise ValueError(f"Out-of-order physical exposures in {path}")
        pivots = {}
        for t in (0,model.EARLY_TICK,model.LIFT_PHASE_TICKS-1):
            ids = np.flatnonzero((phase==3)&(tick==t))
            if len(ids)>1:
                raise ValueError(f"Archive contains multiple first-grasp roll-ins at {path}")
            if ids.size:
                pivots[t]=int(ids[0])
        if 0 not in pivots or model.EARLY_TICK not in pivots:
            return dict(row,reason="no_phase3_entry_and_early_exposure"),None
        if legacy:
            contacts = f["contacts"]
            z = f["cube_world"][:,2]
            # Orientation was not recorded. Bound the vertical half extent of a rotated cube.
            lo,hi = z-np.sqrt(3.)*CUBE_HALF_SIZE_M,z-CUBE_HALF_SIZE_M
            a,c = None,None
        else:
            a,c = f["arms"].tolist().index("right"), f["colors"].tolist().index("red")
            contacts = f["contacts"][:,a,c]
            lo=hi=f["cube_bottom_m"][:,c]
        if (not np.isin(contacts,[0,1,2]).all() or not np.isfinite(lo).all() or not np.isfinite(hi).all()):
            raise ValueError(f"Invalid grasp contact or height label in {path}")
        late=(phase==3)&(tick>=model.EARLY_TICK)
        next_phase=np.flatnonzero((phase==4)&(tick==0)&(steps>steps[pivots[model.EARLY_TICK]]))
        if len(next_phase):
            late[next_phase[0]]=True
        has_final=model.LIFT_PHASE_TICKS-1 in pivots
        label=label_scene(task,contacts,lo,hi,late,bool(win),has_final)
        idx=list(pivots.values())
        front,wrist,q = f["front"][idx],f["wrist"][idx],f["q"][idx]
        if not legacy:
            wrist,q=wrist[:,a],q[:,a]
        if (front.shape!=wrist.shape or front.shape!=(len(idx),3,96,128) or front.dtype!=np.uint8 or wrist.dtype!=np.uint8
                or q.shape!=(len(idx),6) or not np.isfinite(q).all()):
            raise ValueError(f"Invalid stored RGB or measured joints in {path}")
        if label=="clear_miss" and task=="stack" and win:
            # An official eventual win is positive evidence against intervention even if the
            # archived grasp witness is sparse. Course failure alone never labels a Stack grasp.
            label="uncertain"
        row.update(eligible=True,label=label,has_final=has_final,observed_phase3_ticks=list(pivots),
                   max_fingers=int(np.max(contacts[late])),max_bottom_low_m=float(np.max(lo[late])),
                   max_bottom_high_m=float(np.max(hi[late])))
        return row,(front.transpose(0,2,3,1),wrist.transpose(0,2,3,1),q)


def collect(data,task,sensor,batch_size):
    rows,windows,seen=[],{},set()
    for split in ("training","validation"):
        paths=sorted((data/split).glob("scene-*.npz"))
        if not paths:
            raise ValueError(f"No {split} scene shards at {data}")
        pending=[]
        def encode_pending():
            if not pending:
                return
            images = [np.concatenate([p[i] for _,p in pending]) for i in range(3)]
            vectors = model.encode(sensor,*images)
            offset=0
            for rec,p in pending:
                n=len(p[2])
                frames=vectors[offset:offset+n]
                windows[rec["seed"]]=np.stack([model.example(frames[0],frame,tick)
                    for frame,tick in zip(frames[1:],rec["observed_phase3_ticks"][1:],strict=True)])
                offset+=n
            pending.clear()
        for path in paths:
            rec,sample=unpack(path,task,split)
            if rec["seed"] in seen:
                raise ValueError(f"Repeated or cross-split monitor layout {rec['seed']}")
            seen.add(rec["seed"])
            rec["scene_sha256"]=digest(path)
            rows.append(rec)
            if sample is not None:
                pending.append((rec,sample))
                if sum(len(p[2]) for _,p in pending)>=batch_size:
                    encode_pending()
        encode_pending()
    return rows,windows


def split_validation(rows,seed):
    """A stratified, seeded split of complete validation layouts, frozen before scoring."""
    buckets={}
    for r in rows:
        if r["split"]=="validation" and r["eligible"]:
            buckets.setdefault(r["label"],[]).append(r)
    for label,values in buckets.items():
        ordered=sorted(values,key=lambda r:sha256(f"{seed}/{r['seed']}".encode()).digest())
        for i,r in enumerate(ordered):
            r["validation_role"]="calibration" if i%2==0 else "audit"


def fit(train,windows,args,device):
    x=np.concatenate([windows[r["seed"]] for r in train])
    label=np.concatenate([np.full(len(windows[r["seed"]]),float(r["label"]=="clear_miss"),np.float32) for r in train])
    counts=Counter(r["label"]=="clear_miss" for r in train)
    if min(counts[False],counts[True])<2:
        raise ValueError("At least two training layouts of each binary outcome are needed for the monitor")
    mass=np.concatenate([np.full(len(windows[r["seed"]]), .5/(counts[r["label"]=="clear_miss"]*len(windows[r["seed"]])),
                                 dtype=np.float32) for r in train])
    # Standardize using training states only, with each layout and each class receiving equal mass.
    center=np.average(x,axis=0,weights=mass)
    scale=np.sqrt(np.average((x-center)**2,axis=0,weights=mass)).clip(.01,None)
    torch.manual_seed(args.seed)
    net=model.Monitor().to(device)
    net.center.copy_(torch.as_tensor(center,device=device))
    net.scale.copy_(torch.as_tensor(scale,device=device))
    xt,yt,wt=(torch.as_tensor(v,device=device) for v in (x,label,mass))
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.002)
    losses=[]
    for epoch in range(args.epochs):
        loss=(F.binary_cross_entropy_with_logits(net(xt),yt,reduction="none")*wt).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    return net.eval(),losses


def threshold_for(protected,max_rate):
    if not protected:
        return 1.000001
    scores=np.sort(np.asarray(protected,dtype=float))[::-1]
    allowed=int(math.floor(max_rate*len(scores)))
    return float(np.nextafter(scores[allowed],np.inf))


def wilson_upper(errors,n):
    if not n:
        return None
    z=1.6448536269514722
    p=errors/n
    return float((p+z*z/(2*n)+z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n))


def stats(rows,threshold):
    output={}
    for name,selected in (("all",rows),("protected",[r for r in rows if r["label"]!="clear_miss"]),
                          ("verified_held_or_success",[r for r in rows if r["label"]=="held_or_course_win"]),
                          ("uncertain",[r for r in rows if r["label"]=="uncertain"]),
                          ("clear_miss",[r for r in rows if r["label"]=="clear_miss"])):
        n=len(selected)
        early=sum(r["early_score"]>=threshold for r in selected)
        triggered=[r["seed"] for r in selected if r["final_score"] is not None and
                   min(r["early_score"],r["final_score"])>=threshold]
        late=sum(r["final_score"] is not None for r in selected)
        output[name]=dict(layouts=n,late_exposure=late,
            early_positive=early,early_positive_rate=early/n if n else None,early_wilson_upper_95=wilson_upper(early,n),
            triggered=len(triggered),rate=len(triggered)/n if n else None,one_sided_wilson_upper_95=wilson_upper(len(triggered),n),
            rate_given_late_exposure=len(triggered)/late if late else None,
            late_exposure_wilson_upper_95=wilson_upper(len(triggered),late),
            triggered_seeds=triggered)
    return output


def run(args):
    if (args.seed<0 or not 0<=args.max_false_retry<1 or args.epochs<1 or not args.lr>0
            or not np.isfinite(args.lr) or args.batch_size<1):
        raise ValueError("Invalid monitoring training schedule")
    root,data,out=args.root.resolve(),args.data.resolve(),args.output.resolve()
    bundle=(root/args.bundle).resolve()
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device=select_device(args.device)
    sensor=MetricSensor(root,bundle,device=str(device))
    if sensor.task!=args.task:
        raise ValueError("Frozen sensor and monitor tasks differ")
    rows,windows=collect(data,args.task,sensor,args.batch_size)
    train=[r for r in rows if r["eligible"] and r["split"]=="training"]
    valid=[r for r in rows if r["eligible"] and r["split"]=="validation"]
    if (set(r["seed"] for r in train)&set(sensor.split_seeds["validation"]) or
            set(r["seed"] for r in valid)&set(sensor.split_seeds["training"])):
        raise ValueError("A monitor split crosses the frozen vision model's layout split")
    split_validation(rows,args.seed)
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(format=model.FORMAT,task=args.task,scene_root=str(data),vision_sha256=digest(bundle),
        vision_checkpoint_sha256=sensor.checkpoint_sha256,frozen_sensor_split_seeds=sensor.split_seeds,
        training_seeds=[r["seed"] for r in rows if r["split"]=="training"],
        validation_seeds=[r["seed"] for r in rows if r["split"]=="validation"],
        calibration_seeds=[r["seed"] for r in valid if r["validation_role"]=="calibration"],
        audit_seeds=[r["seed"] for r in valid if r["validation_role"]=="audit"],seed=args.seed,epochs=args.epochs,lr=args.lr,
        max_empirical_false_retry=args.max_false_retry,read_splits=["training","validation"],schema=model.SCHEMA,
        labels="clear miss: late observed cube bottom upper bound <=8mm and zero pad contacts; protected: Lift course win or two pads >=15mm or pad >=40mm; remaining scenes are conservative negatives",
        validation="one scene one outcome; threshold selected on calibration half only, audit opens once; original sensor may have used its own validation for checkpoint selection",
        eligible_counts={s:dict(Counter(r.get("label",r.get("reason","unknown")) for r in rows if r["split"]==s))
                         for s in ("training","validation")})
    write_json(out/"protocol.json",protocol)
    insufficient=not valid or min(Counter(r["label"]=="clear_miss" for r in train)[k] for k in (True,False))<2
    if insufficient:
        with (out/"scenes.jsonl").open("x",encoding="utf-8") as log:
            for row in rows:
                print(json.dumps(row,allow_nan=False),file=log)
        write_json(out/"support.json",dict(active=False,reason="insufficient phase-matched training or validation outcomes",
                                         counts=protocol["eligible_counts"]))
        return out/"support.json"
    net,losses=fit(train,windows,args,device)
    with torch.inference_mode():
        for rec in train+valid:
            prob=net(torch.as_tensor(windows[rec["seed"]],device=device)).sigmoid().cpu().tolist()
            rec.update(early_score=prob[0],final_score=prob[1] if len(prob)>1 else None)
    calibration=[r for r in valid if r["validation_role"]=="calibration"]
    audit=[r for r in valid if r["validation_role"]=="audit"]
    # Protect early-terminating successful Lifts as well. A ceiling on ALL early
    # false alarms is conservative for the deployed conjunction of two fresh exposures.
    protected=[r for r in calibration if r["label"]!="clear_miss"]
    held=[r for r in protected if r["label"]=="held_or_course_win"]
    threshold=max(threshold_for([r["early_score"] for r in g],args.max_false_retry) for g in (protected,held))
    reports={}
    for group,records in (("training",train),("calibration",calibration),("audit",audit)):
        reports[group]=dict(all=stats(records,threshold),by_strength={
            str(s):stats([r for r in records if r["strength"]==s],threshold) for s in (0.,.55,1.)})
    issues=[]
    for part in ("calibration","audit"):
        res=reports[part]["all"]
        for k in ("protected","verified_held_or_success"):
            late_rate=res[k]["rate_given_late_exposure"]
            if (not res[k]["layouts"] or res[k]["rate"]>args.max_false_retry
                    or (late_rate is not None and late_rate>args.max_false_retry)
                    or (args.task=="stack" and not res[k]["late_exposure"])):
                issues.append(f"{part} {k} lacks coverage or exceeds the observed false-retry bound")
        if not res["clear_miss"]["triggered"]:
            issues.append(f"{part} has no correctly triggered clear miss")
    enabled=not issues
    with (out/"scenes.jsonl").open("x",encoding="utf-8") as log:
        for row in rows:
            print(json.dumps(row,allow_nan=False),file=log)
    artifact=dict(format=model.FORMAT,schema=model.SCHEMA,task=args.task,network=net.cpu().state_dict(),
        vision_sha256=sensor.bundle_sha256,vision_checkpoint_sha256=sensor.checkpoint_sha256,
        threshold=threshold,enabled=enabled,support_issues=issues,protocol_sha256=digest(out/"protocol.json"),
        scene_receipt_sha256=digest(out/"scenes.jsonl"))
    path=out/"monitor.pt"
    _atomic_torch_save(artifact,path)
    write_json(out/"validation.json",dict(enabled=enabled,issues=issues,threshold=threshold,max_false_retry=args.max_false_retry,
        summary=reports,monitor_sha256=digest(path),training_losses=losses,uncertainty="one-sided 95% Wilson upper limits over distinct layouts"))
    return path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda","auto"),default="auto")
    p.add_argument("--batch-size",type=int,default=48)
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--max-false-retry",type=float,default=.02)
    p.add_argument("--seed",type=int,default=419)
    print(run(p.parse_args(argv)),flush=True)


if __name__=="__main__":
    main()
