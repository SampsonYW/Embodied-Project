"""Evaluate the original frozen wrist XYZ and visibility heads on active-arm exposures."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.grasp_vision.train import distance_summary, visibility_summary
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT, write_json
from .front_audit import KNOWN_SORT_SEED, LEGACY, METRIC, regime, stage_name
from .vision import ARM_COLORS, MetricSensor, task_colors


def inventory(roots,split,task,lineage):
    # A validation-only invocation does not even enumerate the blind directories.
    partitions=("training","validation") if split=="validation" else ("training","validation","blind")
    trained=set(map(int,lineage["training"]))
    previous_val=set(map(int,lineage["validation"]))
    if trained & previous_val:
        raise ValueError("The frozen visual lineage shares training and validation scenes")
    banned=trained | (previous_val if split=="blind" else set())
    seen={}
    selected=[]
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Missing visual dataset {root}")
        for part in partitions:
            for p in sorted((root/part).glob("*.npz")):
                with np.load(p,allow_pickle=False) as f:
                    ids=f["seed"]
                    if (ids.ndim!=1 or not len(ids) or ids.dtype.kind not in "iu" or np.any(ids!=ids[0])
                            or str(f["split"].item())!=part or ("task" in f and str(f["task"].item())!=task)):
                        raise ValueError(f"Invalid scene layout or split in {p}")
                    seed=int(ids[0])
                if seed<0 or (p.stem.startswith("scene-") and (not p.stem[6:].isdigit() or int(p.stem[6:])!=seed)):
                    raise ValueError(f"Filename and layout disagree at {p}")
                if seed in seen:
                    raise ValueError(f"Duplicate layout {seed} in {p} and {seen[seed]}")
                seen[seed]=p
                if part==split:
                    if seed in banned or (task=="sort" and seed==KNOWN_SORT_SEED):
                        raise ValueError(f"Previously fitted or inspected {split} layout {seed}")
                    selected.append((seed,p))
    if not selected:
        raise ValueError(f"No complete {split} scene shards in the specified roots")
    return selected


def scene(p,task,split,seed):
    arms,colors=TASKS[task].arms,task_colors(task)
    with np.load(p,allow_pickle=False) as f:
        ids=f["seed"]
        n=len(ids)
        if str(f["split"].item())!=split or ids.shape!=(n,) or not n or np.any(ids!=seed):
            raise ValueError("Wrist labels changed after the scene inventory")
        phase,step,strength=f["phase"],f["step"],f["strength"]
        mode=str(f["roll_in"].item()) if "roll_in" in f else "legacy_lift"
        if str(f["format"].item())==LEGACY and task=="lift":
            rgb,q=f["wrist"][:,None],f["q"][:,None]
            rel,vis,area=f["wrist_rel"][:,None,None],f["visible"][:,None,None],f["wrist_red_area_px"][:,None,None]
            active=np.where(phase>=0,ARM_INDEX["right"],-1)
            if "wrist_mask_bits" in f:
                bits=f["wrist_mask_bits"]
                if (bits.dtype!=np.uint8 or bits.shape!=(n,IMAGE_HW[0],IMAGE_HW[1]//8) or
                        not np.array_equal(np.any(bits,axis=(-2,-1)),vis[:,0,0].astype(bool))):
                    raise ValueError("Lift wrist renderer mask disagrees with its visibility")
        elif (str(f["format"].item())==METRIC and str(f["task"].item())==task and
              tuple(f["colors"].tolist())==colors and tuple(f["arms"].tolist())==arms):
            rgb,q,rel,vis,area,active=(f[k] for k in ("wrist","q","wrist_rel","visible","wrist_area_px","active_arm"))
        else:
            raise ValueError("Unknown wrist dataset or mismatched color/arm order")
        ticks=f["phase_tick"]
        retries=f["retries_by_arm"] if "retries_by_arm" in f else None
    shape=(n,len(arms),len(colors))
    if (rgb.shape!=(n,len(arms),3,*IMAGE_HW) or rgb.dtype!=np.uint8 or q.shape!=(n,len(arms),6) or
            rel.shape!=(*shape,3) or vis.shape!=shape or area.shape!=shape or
            any(x.shape!=(n,) for x in (active,step,phase,ticks,strength)) or not np.isin(vis,(0,1)).all()
            or not all(np.isfinite(x).all() for x in (q,rel,area,strength)) or np.max(np.abs(q))>2*np.pi
            or np.max(np.abs(rel))>4 or np.any(area<0) or np.any(area>np.prod(IMAGE_HW))
            or np.any(vis.astype(bool)&(area<.5-1e-5)) or np.any(np.diff(step.astype(np.int64))<=0)
            or not np.allclose(strength,(0.,.55,1.)[seed%3],atol=1e-5,rtol=0)
            or (retries is not None and (retries.shape!=(n,len(arms)) or np.any(retries<0)))):
        raise ValueError("Invalid wrist RGB, joint units, visibility/area, phase clock or target coordinates")
    return dict(rgb=rgb,q=q,rel=rel,vis=vis.astype(bool),area=area,active=active,phase=phase,
                ticks=ticks,step=step,strength=strength,mode=mode,retries=retries)


def rows(sensor,packet,seed,path,batch_size,stages):
    arms,colors=TASKS[sensor.task].arms,task_colors(sensor.task)
    for a,arm in enumerate(arms):
        indices=np.flatnonzero((packet["active"]==ARM_INDEX[arm])&np.isin(packet["phase"],stages))
        for start in range(0,len(indices),batch_size):
            at=indices[start:start+batch_size]
            rgb=packet["rgb"][at,a].transpose(0,2,3,1)
            enc=sensor.encode_views(rgb)
            result=sensor.wrist_encoded(enc,packet["q"][at,a],arm)
            for color in ARM_COLORS[sensor.task][arm]:
                c=colors.index(color)
                xyz,prob=(v.detach().cpu().numpy() for v in result[color])
                if (xyz.shape!=(len(at),3) or prob.shape!=(len(at),) or not np.isfinite(xyz).all()
                        or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1))):
                    raise ValueError("Invalid frozen wrist prediction")
                visible,area=packet["vis"][at,a,c],packet["area"][at,a,c]
                classes=regime(visible,area)
                target=packet["rel"][at,a,c]
                errors=np.linalg.norm(xyz-target,axis=1)*1000
                for j,i in enumerate(at):
                    yield dict(seed=seed,shard=str(path),row=int(i),step=int(packet["step"][i]),
                               phase=int(packet["phase"][i]),stage=stage_name(packet["phase"][i],packet["mode"]),
                               phase_tick=int(packet["ticks"][i]),arm=arm,color=color,roll_in=packet["mode"],
                               active_arm_retries=int(packet["retries"][i,a]) if packet["retries"] is not None else None,
                               strength=round(float(packet["strength"][i]),2),visibility=classes[j],area_px=float(area[j]),
                               renderer_visible=bool(visible[j]),probability=float(prob[j]),predicted_visible=bool(prob[j]>=.5),
                               target_wrist_xyz_m=target[j].tolist(),predicted_wrist_xyz_m=xyz[j].tolist(),
                               error_mm=float(errors[j]))


def summary(data):
    groups=defaultdict(list)
    for r in data:
        for source in (None,r["roll_in"]):
            for strength in (None,r["strength"]):
                groups[(r["arm"],r["color"],r["stage"],strength,source)].append(r)
    result=[]
    for (arm,color,stage,strength,source),g in groups.items():
        seeds=np.array([r["seed"] for r in g],np.int64)
        err=np.array([r["error_mm"] for r in g])
        p=np.array([r["probability"] for r in g])
        regimes=np.array([r["visibility"] for r in g])
        labeled=np.array([r["renderer_visible"] for r in g])
        hidden=regimes=="hidden"
        clear=regimes=="clear"
        accepted=p>=.5
        hidden_seeds=np.unique(seeds[hidden])
        fp=hidden&accepted
        fp_seeds=np.unique(seeds[fp])
        upper=None
        if len(hidden_seeds):
            k,n=len(fp_seeds),len(hidden_seeds)
            fraction=k/n
            z=1.644854
            upper=float((fraction+z*z/(2*n)+z*np.sqrt(fraction*(1-fraction)/n+z*z/(4*n*n)))/(1+z*z/n))
        delta=1000*(np.array([r["predicted_wrist_xyz_m"] for r in g])-np.array([r["target_wrist_xyz_m"] for r in g]))
        result.append(dict(arm=arm,color=color,stage=stage,strength=strength,roll_in=source,
            frames=len(g),episodes=len(np.unique(seeds)),clear_xyz_error=distance_summary(err,seeds,clear),
            clear_abs_error_by_axis={name:distance_summary(np.abs(delta[:,j]),seeds,clear) for j,name in enumerate(("x","y","z"))},
            visible_xyz_error=distance_summary(err,seeds,labeled),
            partial_xyz_error=distance_summary(err,seeds,regimes=="partial"),
            clear_predicted_visible_xyz_error=distance_summary(err,seeds,clear&accepted),
            published_visibility=visibility_summary(p,labeled,seeds,np.ones(len(g),bool)),
            clear_recall=dict(true_positive=int((clear&accepted).sum()),clear_frames=int(clear.sum()),
                              recall=float(accepted[clear].mean()) if clear.any() else None),
            hidden_false_visible=dict(false_positive_frames=int(fp.sum()),fully_hidden_frames=int(hidden.sum()),
                frame_rate=float(accepted[hidden].mean()) if hidden.any() else None,
                episodes_with_false_positive=len(fp_seeds),episodes_with_hidden=len(hidden_seeds),
                one_sided_95_wilson_upper_episode_rate=upper)))
    return result


def run(args):
    root,out=Path(args.root).resolve(),Path(args.output)
    out=root/out
    if args.batch_size<1 or (out.exists() and any(out.iterdir())):
        raise ValueError("Choose a positive batch size and a new wrist audit output")
    sensor=MetricSensor(root,args.bundle,device=args.device)
    if sensor.task!=args.task:
        raise ValueError("Wrong task-specific metric bundle")
    lineage={k:set(map(int,sensor.split_seeds[k])) for k in ("training","validation")}
    for path in args.lineage:
        inherited=json.loads((root/path).read_bytes())
        for k in lineage:
            lineage[k].update(map(int,inherited[k]))
    datasets=[root/p for p in args.data]
    layouts=inventory(datasets,args.split,args.task,lineage)
    stages=sorted(set(args.stages))
    if not stages or not set(stages)<={1,2,3,5,6}:
        raise ValueError("Use active approach/close/lift/lower/release phases 1, 2, 3, 5, 6")
    out.mkdir(parents=True,exist_ok=True)
    rows_seen=[]
    receipt=[]
    with (out/"wrist_predictions.jsonl").open("x",encoding="utf8") as logs:
        for seed,path in layouts:
            packet=scene(path,args.task,args.split,seed)
            count=0
            for row in rows(sensor,packet,seed,path,args.batch_size,stages):
                print(json.dumps(row,allow_nan=False),file=logs)
                rows_seen.append(row)
                count+=1
            receipt.append(dict(seed=seed,path=str(path),sha256=digest(path),color_exposures=count))
    if not rows_seen:
        raise ValueError("No active-arm wrist exposures for the selected stages")
    write_json(out/"wrist_report.json",dict(task=args.task,split=args.split,bundle_sha256=sensor.bundle_sha256,
        checkpoint_sha256=sensor.checkpoint_sha256,detector_sha256=sensor.outline_sha256,stages=stages,
        published_visibility_threshold=.5,label="Renderer mask >= 0.5 pixel coverage in at least one input cell",
        clear="Renderer-visible and >=8 equivalent input pixels",hidden="Zero projected wrist foreground area",
        coordinates="Cube center minus pad midpoint, fixed gripper link axes; Euclidean XYZ distance in mm",
        primary="All truly clear active-arm exposures, including false negatives. Every stage is reported separately.",
        reused_original_validation_seeds=sorted(s for s,_ in layouts if s in sensor.split_seeds["validation"]),
        input_roots=[dict(path=str(d),selected_layouts=sum(path.parent.parent==d for _,path in layouts)) for d in datasets],
        inputs=receipt,predictions_sha256=digest(out/"wrist_predictions.jsonl"),groups=summary(rows_seen)))
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--task",choices=("lift","stack","sort"),required=True)
    p.add_argument("--data",action="append",type=Path,required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--split",choices=("validation","blind"),required=True)
    p.add_argument("--lineage",type=Path,action="append",default=[],help="Additional fitted-head split_seeds.json")
    p.add_argument("--stages",type=int,nargs="+",default=[2,3],help="2 close / 3 lift; optional 1 descend / 5 lower / 6 release")
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--output",type=Path,required=True)
    print(run(p.parse_args(argv)),flush=True)


if __name__=="__main__":
    main()
