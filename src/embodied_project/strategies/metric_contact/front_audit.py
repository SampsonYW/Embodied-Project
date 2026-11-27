"""Audit scene-disjoint visual labels and compare frozen front estimates on the same RGB."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import front_pair_audit as interventions
from .gripper_geometry import pad_midpoint_in_gripper
from .vision import MetricSensor, task_colors


SPLITS=("training","validation","blind")
STAGES={-5:"controlled_exposure",-4:"scripted_idle",-3:"terminal",-2:"replan",-1:"initial",0:"approach",1:"descend",2:"close",3:"lift",4:"transit",5:"lower",
        6:"release",7:"retreat",8:"park",9:"hold"}
LEGACY="lift_grasp_rgb_supervision_v1"
METRIC="metric_contact_rgb_supervision_v1"
KNOWN_SORT_SEED=67100000


def regime(visible,area):
    return np.where(area==0,"hidden",np.where(visible & (area>=8.),"clear","partial"))


def stage_name(phase,roll_in):
    return "clearance" if phase==9 and roll_in=="deployed" else STAGES[int(phase)]


def inventory(data,fit_data,task,forbidden=()):
    shards=[]
    seen={}
    historical_blind=set()
    for root,fit_only in [(p,False) for p in data]+[(p,True) for p in fit_data]:
        if not root.is_dir():
            raise ValueError(f"Missing visual data root {root}")
        for split in SPLITS:
            for path in sorted((root/split).glob("*.npz")):
                # No RGB, masks, positions or visibility labels are opened at this stage.
                with np.load(path,allow_pickle=False) as z:
                    ids=z["seed"]
                    if (str(z["split"].item())!=split or ids.ndim!=1 or len(ids)==0 or ids.dtype.kind not in "iu" or
                            np.any(ids!=ids[0]) or int(ids[0])<0 or ("task" in z and str(z["task"].item())!=task)):
                        raise ValueError(f"Invalid episode identity in {path}")
                    seed=int(ids[0])
                if task=="sort" and seed==KNOWN_SORT_SEED:
                    raise ValueError(f"The previously inspected Sort regression must remain outside {split}: {path}")
                if seed in seen:
                    raise ValueError(f"Duplicate episode seed {seed} in {seen[seed]} and {path}")
                if path.stem.startswith("scene-") and (not path.stem[6:].isdigit() or int(path.stem[6:])!=seed):
                    raise ValueError(f"Scene filename and seed differ in {path}")
                seen[seed]=str(path)
                if fit_only and split=="blind":
                    historical_blind.add(seed)
                    continue
                shards.append((split,seed,path))
    blind={seed for split,seed,_ in shards if split=="blind"}
    overlap=blind & (set(forbidden)|historical_blind|({KNOWN_SORT_SEED} if task=="sort" else set()))
    if overlap:
        raise ValueError(f"Opened or fitted layouts appear in blind: {sorted(overlap)[:12]}")
    if not shards:
        raise ValueError("No scene shards found")
    return sorted(shards,key=lambda item:(SPLITS.index(item[0]),item[1]))


def unpack_scene(path,task,seed,split=None):
    arms=TASKS[task].arms
    colors=task_colors(task)
    with np.load(path,allow_pickle=False) as z:
        ids=z["seed"]
        if (ids.ndim!=1 or not len(ids) or ids.dtype.kind not in "iu" or np.any(ids!=seed) or
                (split is not None and str(z["split"].item())!=split)):
            raise ValueError("Scene split or seed differs from the audited inventory")
        fmt=str(z["format"].item())
        legacy=fmt==LEGACY and task=="lift"
        if not legacy and (fmt!=METRIC or tuple(z["arms"].tolist())!=arms or tuple(z["colors"].tolist())!=colors):
            raise ValueError("Unexpected task, color order or arm order")
        img=z["front"]
        if img.dtype!=np.uint8 or img.ndim!=4 or img.shape[1:]!=(3,*IMAGE_HW):
            raise ValueError("Expected uint8 front[N,3,96,128]")
        n=len(img)
        if len(ids)!=n:
            raise ValueError("An exposure is missing its scene identity")
        q=z["q"][:,None] if legacy else z["q"]
        wrist=z["wrist"][:,None] if legacy else z["wrist"]
        rel=z["wrist_rel"][:,None,None] if legacy else z["wrist_rel"]
        xy=z["front_xy"][:,None] if legacy else z["front_xy"]
        vis=z["front_visible"][:,None] if legacy else z["front_visible"]
        area=z["front_red_area_px"][:,None] if legacy else z["front_area_px"]
        rot=z["gripper_rotation"][:,None] if legacy else z["gripper_rotation"]
        wvis=z["visible"][:,None,None] if legacy else z["visible"]
        phase=z["phase"]
        active=np.where(phase>=0,ARM_INDEX["right"],-1) if legacy else z["active_arm"]
        step,strength,tick=z["step"],z["strength"],z["phase_tick"]
        mode=str(z["roll_in"].item()) if "roll_in" in z else ("legacy_lift" if legacy else "unspecified")
        outcomes=np.asarray(z["episode_success"]).reshape(-1) if "episode_success" in z else np.array([-1])
        if len(outcomes) not in (1,n) or not np.isin(outcomes,(-1,0,1)).all() or np.any(outcomes!=outcomes[0]):
            raise ValueError("Conflicting physical outcome within one scene")
        success=int(outcomes[0])
        retries=None
        if mode=="deployed":
            retries=z["retries_by_arm"]
            executed,zarm,ztick,terminal=(z[k] for k in ("executed_phase","executed_arm","executed_phase_tick","terminal_frame"))
            if (retries.shape!=(n,len(arms)) or retries.dtype.kind not in "iu" or np.any(retries<0)
                    or np.any(np.diff(retries.astype(np.int64),axis=0)<0) or
                    any(a.shape!=(n,) for a in (executed,zarm,ztick,terminal)) or not np.array_equal(terminal,phase==-3)
                    or terminal.sum()!=1 or not terminal[-1] or success not in (0,1) or
                    np.any((phase==-4)&((active!=-1)|(tick < -1))) or
                    np.any((phase>=0)&((phase!=executed)|(active!=zarm)|(tick!=ztick)))):
                raise ValueError("Inconsistent deployed command phase, retry count or physical terminal exposure")
        if (q.shape!=(n,len(arms),6) or wrist.shape!=(n,len(arms),3,*IMAGE_HW) or wrist.dtype!=np.uint8 or
                rel.shape!=(n,len(arms),len(colors),3) or xy.shape!=(n,len(colors),2) or vis.shape!=(n,len(colors)) or
                area.shape!=vis.shape or wvis.shape!=rel.shape[:-1] or rot.shape!=(n,len(arms),3,3) or
                any(a.shape!=(n,) for a in (phase,active,step,strength,tick))):
            raise ValueError("Visual label dimensions do not match the task and exposure")
        if (not all(np.isfinite(v).all() for v in (q,rel,xy,area,rot,strength)) or
                not all(np.isin(v,(0,1)).all() for v in (vis,wvis)) or
                np.any(area<0) or np.any(area>np.prod(IMAGE_HW)) or np.any(vis.astype(bool)&(area<.5-1e-5)) or
                np.max(np.abs(q))>2*np.pi or np.max(np.abs(xy))>3 or np.max(np.abs(rel))>4 or
                not np.allclose(strength,(0.,.55,1.)[seed%3],rtol=0,atol=1e-5) or
                step.dtype.kind not in "iu" or np.any(np.diff(step.astype(np.int64))<=0) or
                np.any(step<0) or np.any((tick<0)&(phase>=0)) or not np.isin(phase,list(STAGES)).all() or
                not np.isin(active,[-1,*[ARM_INDEX[a] for a in arms]]).all()):
            raise ValueError("Invalid phase clock, RGB visibility, units or strength")
        eye=np.eye(3)
        if not np.allclose(rot.swapaxes(-1,-2)@rot,eye,atol=1e-3) or not np.allclose(np.linalg.det(rot),1,atol=1e-3):
            raise ValueError("Gripper rotation is not a proper rigid rotation")
        masks=None
        if "visibility_schema" in z and (str(z["visibility_schema"].item())!="zbuffer_cube_entity_and_shape_half_pixel_v1"
                or not {"front_mask_bits","cube_shape_ids","cube_entity_ids"}.issubset(z.files)):
            raise ValueError("Unsupported or incomplete rendered instance-visibility contract")
        if "front_mask_bits" in z:
            bits=z["front_mask_bits"][:,None] if legacy else z["front_mask_bits"]
            if bits.shape!=(n,len(colors),IMAGE_HW[0],(IMAGE_HW[1]+7)//8) or bits.dtype!=np.uint8:
                raise ValueError("Invalid packed front mask")
            masks=np.unpackbits(bits,axis=-1,count=IMAGE_HW[1],bitorder="big").astype(bool)
            pixels=masks.sum(axis=(-2,-1))
            if not np.array_equal(pixels>0,vis.astype(bool)) or np.any(.5*pixels>area+1e-4):
                raise ValueError("Instance mask, visibility and covered area contradict one another")
            if legacy and "front_red_pixels" in z and not np.array_equal(z["front_red_pixels"],pixels[:,0]):
                raise ValueError("Legacy front mask disagrees with the recorded red-pixel count")
            for name in ("cube_entity_ids","cube_shape_ids"):
                if name in z:
                    entities=z[name]
                    if (entities.dtype.kind not in "iu" or entities.shape!=(len(colors),) or
                            np.any(entities<=0) or len(np.unique(entities))!=len(colors)):
                        raise ValueError(f"{name} do not distinguish all labeled colors")
        if legacy:
            cube,pad=z["cube_world"],z["pad_mid_world"]
            if (cube.shape!=(n,3) or pad.shape!=(n,3) or not np.allclose(cube[:,:2],xy[:,0],atol=1e-5) or
                    not np.allclose(cube-pad,np.einsum("nij,nj->ni",rot[:,0],rel[:,0,0]),atol=.0002)):
                raise ValueError("Lift world, pad-frame and planar positions disagree")
        paired=None
        if mode==interventions.ROLL_IN:
            paired=interventions.audit_pair(z,img,q,xy,area,masks,regime(vis.astype(bool),area),step,tick)
        elif np.any(phase==-5):
            raise ValueError("Controlled exposure phase requires paired_front_occlusion metadata")
    # Reconstruct independently with measured joints at three temporal anchors per episode.
    pose_errors=[]
    rotation_errors=[]
    for i in np.unique(np.linspace(0,n-1,min(3,n),dtype=int)):
        for j,arm in enumerate(arms):
            fk=kinematics(arm).gripper(q[i,j])
            pad=fk[:3,3]+fk[:3,:3]@pad_midpoint_in_gripper(q[i,j,5])
            recovered=pad+rel[i,j]@fk[:3,:3].T
            pose_errors.extend(np.linalg.norm(recovered[:,:2]-xy[i],axis=1).tolist())
            rotation_errors.append(float(np.max(np.abs(fk[:3,:3]-rot[i,j]))))
    if max(pose_errors)>.020 or max(rotation_errors)>.05:
        raise ValueError(f"Front/wrist and nominal FK disagree (max XY {max(pose_errors)*1e3:.1f} mm, rotation {max(rotation_errors):.3g})")
    return dict(front=img,wrist=wrist,q=q,xy=xy,visible=vis.astype(bool),area=area,masks=masks,phase=phase,
                active=active,step=step,tick=tick,strength=strength,pose_errors=pose_errors,roll_in=mode,
                success=success,retries=retries,paired=paired)


def _digest(*arrays):
    obj=sha256()
    for a in arrays:
        obj.update(np.ascontiguousarray(a).view(np.uint8))
    return obj.digest()


class Audit:
    def __init__(self):
        self.front={}
        self.packets={}
        self.counts=Counter()
        self.coverage=Counter()
        self.rollins=Counter()
        self.paired_checks=[]
        self.source_frames=Counter()
        self.source_seeds=defaultdict(set)
        self.duplicates=[]
        self.pose_errors=[]
        self.rgb_masks=defaultdict(lambda: np.zeros(3,np.float64))
        self.issues=[]
        self.manifest=[]

    def add(self,path,split,seed,task,scene):
        colors=task_colors(task)
        labels=regime(scene["visible"],scene["area"])
        paired=scene.get("paired")
        if paired is None:
            self.rollins[(split,scene["roll_in"],scene["success"])]+=1
        else:
            self.paired_checks.extend(dict(split=split,seed=seed,color=colors[c["pair_id"]],**c) for c in paired["checks"])
        self.pose_errors.extend(scene["pose_errors"])
        for i,image in enumerate(scene["front"]):
            seed_step=(split,int(seed),int(scene["step"][i]))
            source=paired["occluder"][i] if paired is not None else None
            obs_hash=_digest(image)
            packet_hash=_digest(image,scene["wrist"][i],scene["q"][i])
            truth=_digest(scene["visible"][i],scene["area"][i],scene["xy"][i],*(
                (scene["masks"][i],) if scene["masks"] is not None else ()))
            current=(*seed_step,truth,bool(np.any(labels[i]=="clear")),source)
            for kind,key,index in (("front",obs_hash,self.front),("all_views_and_q",packet_hash,self.packets)):
                prior=index.get(key)
                if prior is None:
                    index[key]=current
                else:
                    cross=prior[0]!=split
                    variant=prior[3]!=truth
                    intentional=prior[:2]==seed_step[:2] and prior[5] in interventions.BOOKENDS and source in interventions.BOOKENDS and not variant
                    self.counts[(kind,"cross_split" if cross else "within_split","deliberate_reference_reexposure"
                                 if intentional else "different_labels" if variant else "same_labels")]+=1
                    if len(self.duplicates)<100 and (cross or variant):
                        self.duplicates.append(dict(input=kind,first=prior[:3],again=seed_step,labels_differ=variant,
                                                    crosses_split=cross))
                    if cross and (kind=="all_views_and_q" or prior[4] or current[4]):
                        if len(self.issues)<50:
                            self.issues.append(f"Repeated {kind} input across splits: {prior[:3]} and {seed_step}")
            for c,color in enumerate(colors):
                if paired is None or paired["target"][i]==c:
                    k=(split,interventions.family(source),color,labels[i,c])
                    self.source_frames[k]+=1
                    self.source_seeds[k].add(seed)
                self.coverage[(split,color,float(round(float(scene["strength"][i]),2)),stage_name(scene["phase"][i],scene["roll_in"]),labels[i,c])]+=1
                if scene["masks"] is not None and labels[i,c]=="clear":
                    mask=scene["masks"][i,c]
                    # Photometric sanity check, never a source of instance labels.
                    margin=image[0][mask].astype(np.int16)-image[1][mask].astype(np.int16)
                    if color=="green":
                        margin=-margin
                    self.rgb_masks[(split,color)]+=(len(margin),int(np.count_nonzero(margin>0)),int(margin.sum()))
        self.manifest.append(dict(split=split,seed=seed,path=str(path),sha256=digest(path),rows=len(labels),roll_in=scene["roll_in"],
                                  has_front_masks=scene["masks"] is not None))

    def report(self):
        return dict(complete=not self.issues,issues=self.issues,shards=self.manifest,
            repeated_inputs=[dict(input=k[0],split=k[1],labels=k[2],count=n) for k,n in sorted(self.counts.items())],
            duplicate_examples=self.duplicates,
            rollin_episodes=[dict(split=k[0],roll_in=k[1],episode_success=k[2],episodes=n) for k,n in sorted(self.rollins.items())],
            controlled_pairs=self.paired_checks,
            target_exposure_by_source=[dict(split=k[0],source_family=k[1],color=k[2],visibility=k[3],frames=n,
                independent_layouts=len(self.source_seeds[k])) for k,n in sorted(self.source_frames.items())],
            exposure=[dict(split=k[0],color=k[1],strength=k[2],stage=k[3],visibility=k[4],frames=n)
                      for k,n in sorted(self.coverage.items())],
            clear_mask_color_support=[dict(split=k[0],color=k[1],pixels=int(v[0]),
                fraction_labeled_channel_beats_other=float(v[1]/v[0]),mean_labeled_channel_margin_uint8=float(v[2]/v[0]))
                for k,v in sorted(self.rgb_masks.items()) if v[0]],
            fk_front_wrist_check_mm=distances(1000*np.array(self.pose_errors)))


def distances(x):
    a=np.asarray(x,dtype=float)
    return dict(n=len(a),median_mm=float(np.median(a)) if len(a) else None,
                p90_mm=float(np.quantile(a,.9)) if len(a) else None)


def predictions(base,head,images,colors):
    rgb=np.ascontiguousarray(images.transpose(0,2,3,1))
    encoded=base.encode_views(rgb)
    old=base.front_encoded(encoded,colors)
    new=head.predict_encoded(encoded,colors)
    result={}
    for color in colors:
        old_xy=old[color].detach().cpu().numpy()
        xy,probability,accepted=map(np.asarray,new[color])
        if (old_xy.shape!=(len(images),2) or xy.shape!=old_xy.shape or probability.shape!=(len(images),) or
                accepted.dtype!=bool or accepted.shape!=probability.shape or not np.isfinite(old_xy).all() or
                not np.isfinite(xy[accepted]).all() or not np.isfinite(probability).all() or
                np.any((probability<0)|(probability>1))):
            raise ValueError("Frozen front readout returned invalid coordinates, probability or acceptance")
        result[color]=(old_xy,xy,probability,accepted)
    return result


def score_rows(base,head,scene,seed,path,size):
    colors=task_colors(base.task)
    regimes=regime(scene["visible"],scene["area"])
    for begin in range(0,len(scene["front"]),size):
        batch=scene["front"][begin:begin+size]
        result=predictions(base,head,batch,colors)
        for c,color in enumerate(colors):
            old,xy,p,accept=result[color]
            for j in range(len(batch)):
                i=begin+j
                truth=scene["xy"][i,c]
                mask=scene["masks"]
                edge=None if mask is None else bool(mask[i,c,0].any() or mask[i,c,-1].any() or
                                                    mask[i,c,:,0].any() or mask[i,c,:,-1].any())
                accepted=bool(accept[j])
                retries=scene["retries"]
                retry_counts=None if retries is None else dict(zip(TASKS[base.task].arms,retries[i].astype(int).tolist(),strict=True))
                paired=scene.get("paired")
                source=str(paired["occluder"][i]) if paired is not None else None
                yield dict(shard=str(path),row=i,seed=seed,step=int(scene["step"][i]),phase_tick=int(scene["tick"][i]),
                           roll_in=scene["roll_in"],episode_success=scene["success"] if paired is None else None,retries_by_arm=retry_counts,
                           source_family=interventions.family(source),occlusion_source=source,
                           occlusion_variant=str(paired["variant"][i]) if paired is not None else None,
                           occlusion_pair_id=int(paired["pair"][i]) if paired is not None else None,
                           occlusion_target_color=colors[paired["target"][i]] if paired is not None else None,
                           occlusion_arm={-1:None,0:"left",1:"right"}[int(paired["arm"][i])] if paired is not None else None,
                           prop_front_area_px=float(paired["prop_area"][i]) if paired is not None else None,
                           intervention_target=bool(paired is not None and c==paired["target"][i]),
                           color=color,active_arm={-1:"none",0:"left",1:"right"}[int(scene["active"][i])],
                           strength=round(float(scene["strength"][i]),2),stage=stage_name(scene["phase"][i],scene["roll_in"]),
                           visibility=regimes[i,c],visible=bool(scene["visible"][i,c]),area_px=float(scene["area"][i,c]),
                           mask_touches_edge=edge,old_accepted=True,new_accepted=accepted,new_probability=float(p[j]),
                           truth_world_xy_m=truth.tolist(),old_xy_m=old[j].tolist(),
                           new_xy_m=xy[j].tolist() if accepted else None,
                           old_error_mm=float(np.linalg.norm(old[j]-truth)*1000),
                           new_error_mm=float(np.linalg.norm(xy[j]-truth)*1000) if accepted else None)


def metrics(rows,method):
    kept=[r for r in rows if r[method+"_accepted"]]
    hidden=[r for r in rows if r["visibility"]=="hidden"]
    clear=[r for r in rows if r["visibility"]=="clear"]
    partial=[r for r in rows if r["visibility"]=="partial"]
    visible=[r for r in rows if r["visible"]]
    def rate(a,key):
        return dict(numerator=sum(key(r) for r in a),denominator=len(a),
                    rate=sum(key(r) for r in a)/len(a) if a else None)
    def accept(r):
        return r[method+"_accepted"]
    hidden_ids={r["seed"] for r in hidden}
    false_ids={r["seed"] for r in hidden if accept(r)}
    rate_hi=None
    if hidden_ids:
        n,k=len(hidden_ids),len(false_ids)
        frac=k/n
        z=1.644854
        rate_hi=float((frac+z*z/(2*n)+z*np.sqrt(frac*(1-frac)/n+z*z/(4*n*n)))/(1+z*z/n))
    clear_err=[r[method+"_error_mm"] for r in kept if r["visibility"]=="clear"]
    common=[r for r in clear if r["new_accepted"] and r["old_accepted"]]
    by_visibility={}
    for name,cohort in (("hidden",hidden),("partial",partial),("clear",clear)):
        reported=[r for r in cohort if accept(r)]
        by_visibility[name]=dict(frames=len(cohort),episodes=len({r["seed"] for r in cohort}),
                                 accepted_distance=distances([r[method+"_error_mm"] for r in reported]))
    return dict(hidden_false_localization=rate(hidden,accept),
                episodes_with_hidden_false_localization=dict(affected=len(false_ids),with_hidden=len(hidden_ids),
                    one_sided_95_wilson_upper=rate_hi),clear_recall=rate(clear,accept),
                visible_recall=rate(visible,accept),partial_acceptance=rate(partial,accept),
                clear_and_within_10mm=rate(clear,lambda r:accept(r) and r[method+"_error_mm"]<=10),
                clear_and_within_20mm=rate(clear,lambda r:accept(r) and r[method+"_error_mm"]<=20),
                accepted_clear_error=distances(clear_err),
                common_accepted_clear_error=distances([r[method+"_error_mm"] for r in common]),
                position_by_visibility=by_visibility)


def summaries(rows,*,by_stage=True):
    groups=defaultdict(list)
    for r in rows:
        color,strength,stage=r["color"],r["strength"],r["stage"]
        keys=[(color,None,None),(color,strength,None)]
        if by_stage:
            keys.extend(((color,None,stage),(color,strength,stage)))
        for k in keys:
            groups[k].append(r)
    output=[]
    for (color,strength,stage),group in groups.items():
        by_seed=defaultdict(list)
        for row in group:
            by_seed[row["seed"]].append(row)
        all_metrics={method:metrics(group,method) for method in ("old","new")}
        paired={}
        seeds=list(by_seed)
        per_seed={s:{method:metrics(by_seed[s],method) for method in ("old","new")} for s in seeds}
        for key in ("hidden_false_localization","clear_recall","clear_and_within_10mm","clear_and_within_20mm"):
            values=[(v["old"][key]["rate"],v["new"][key]["rate"]) for v in per_seed.values()
                    if v["old"][key]["denominator"]]
            delta=np.asarray([new-old for old,new in values])
            # One vote per independent episode, irrespective of episode length. Never treat frames as iid.
            interval=None
            if len(delta)>=2:
                rng=np.random.default_rng(9041)
                means=rng.choice(delta,(300,len(delta)),replace=True).mean(axis=1)
                interval=np.quantile(means,[.025,.975]).tolist()
            paired[key]=dict(episodes=len(values),old=float(np.mean([v[0] for v in values])) if values else None,
                             new=float(np.mean([v[1] for v in values])) if values else None,
                             mean_new_minus_old=float(delta.mean()) if len(delta) else None,paired_bootstrap_95=interval)
        output.append(dict(color=color,strength=strength,stage=stage,frames=len(group),episodes=len(seeds),
                           **all_metrics,episode_balanced_paired=paired))
    return output


def source_comparison(rows):
    natural=[r for r in rows if r["source_family"]=="natural_rollout"]
    focused=[r for r in rows if r["intervention_target"]]
    families={}
    for name in ("robot_arm","additional_object","controlled_reference_or_reveal"):
        selected=[r for r in focused if r["source_family"]==name]
        families[name]=dict(independent_layouts=len({r["seed"] for r in selected}),target_exposures=len(selected),
                            paired_summary=summaries(selected,by_stage=False))
    by_variant=defaultdict(list)
    for r in focused:
        by_variant[(r["color"],r["occlusion_source"],r["occlusion_variant"])].append(r)
    return dict(natural_layouts=len({r["seed"] for r in natural}),paired_summary=summaries(natural),
        completed_natural_episodes=len({r["seed"] for r in natural if r["episode_success"] in (0,1)}),
        controlled_layouts=len({r["seed"] for r in focused}),controlled_by_source=families,
        controlled_by_intervention=[dict(color=k[0],occlusion_source=k[1],occlusion_variant=k[2],target_exposures=len(g),
            independent_layouts=len({r["seed"] for r in g}),old=metrics(g,"old"),new=metrics(g,"new"))
            for k,g in sorted(by_variant.items())],
        controlled_clear_hidden_clear=interventions.paired_recovery(focused))


def deployed_breakdown(rows):
    groups=defaultdict(list)
    for r in rows:
        if r["roll_in"]!="deployed":
            continue
        retry=any(r["retries_by_arm"].values())
        for event in ("after_any_retry" if retry else "before_any_retry",r["stage"]):
            groups[(r["color"],r["episode_success"],event)].append(r)
    return [dict(color=k[0],course_success=bool(k[1]),event=k[2],frames=len(g),episodes=len({r["seed"] for r in g}),
                 old=metrics(g,"old"),new=metrics(g,"new")) for k,g in sorted(groups.items())]


def sort_regression(path,base,head,out):
    if base.task!="sort":
        raise ValueError("The archived two-wrist occlusion scenario is Sort-specific")
    output=[]
    for line in (path/"samples.jsonl").read_bytes().splitlines():
        item=json.loads(line)
        if "file" not in item:
            continue
        with np.load(path/item["file"],allow_pickle=False) as f:
            img=np.asarray(f["front"])
        values=predictions(base,head,img.transpose(2,0,1)[None],task_colors("sort"))
        for color,(xy0,xy1,p,keep) in values.items():
            output.append(dict(archival_input=item["file"],seed=KNOWN_SORT_SEED,condition=item.get("case"),
                               arm=item["arm"],stage=STAGES[item["stage"]],tick=item["tick"],color=color,
                               old_xy_m=xy0[0].tolist(),new_xy_m=xy1[0].tolist() if keep[0] else None,
                               new_probability=float(p[0]),new_accepted=bool(keep[0])))
    if not output:
        raise ValueError("No paired front exposures in the Sort regression archive")
    write_json(out/"sort_regression.json",dict(rows=output,independent=False,
               reference="Previously inspected case. No renderer visibility labels in the probe. Predictions only."))


def run(args):
    root=Path(args.root).resolve()
    out=root/args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    if args.batch_size<1 or (not args.audit_only and (not args.bundle or not args.artifact)):
        raise ValueError("Frozen comparison requires --bundle and --artifact with positive batch size")
    forbidden=set()
    for path in args.prior_protocol:
        record=json.loads((root/path).read_bytes())
        ids=record.get("layout_seeds",record.get("blind_layout_seeds"))
        if ids is None:
            raise ValueError(f"Expected prior blind protocol.layout_seeds in {path}")
        forbidden.update(map(int,ids))
    base=head=None
    protocol=dict(task=args.task,audit_only=args.audit_only,prior_protocol=[str(p) for p in args.prior_protocol],
                  old="Frozen base metric XY always returns a finite estimate. Raw sensor comparison.",
                  new="Frozen front head with published per-color cutoffs.",
                  labels="hidden: zero projected area; clear: positive renderer visibility and at least 8 equivalent pixels; partial: other",
                  metric_coordinates="world XY Euclidean distance in millimetres; one bootstrap unit per distinct layout seed",
                  sources="paired_summary is natural-rollout data only. Robot/added-object stress uses only the targeted color. Bookends reuse the same layout and contribute no course episodes.",
                  data_roots=[str(p) for p in args.data],fit_data_roots=[str(p) for p in args.fit_data])
    if not args.audit_only:
        from .front_visibility import FrontSensor
        artifact=root/args.artifact
        frozen=digest(artifact)
        base=MetricSensor(root,args.bundle,device=args.device)
        head=FrontSensor(base,artifact,device=args.device)
        if base.task!=args.task or digest(artifact)!=frozen:
            raise ValueError("Task or frozen checkpoint changed before evaluation")
        for source in (base.split_seeds,head.split_seeds):
            if not isinstance(source,dict) or not {"training","validation"}<=source.keys():
                raise ValueError("Front or inherited sensor did not publish fitting and validation layouts")
            if set(map(int,source["training"])) & set(map(int,source["validation"])):
                raise ValueError("A frozen visual source shared layouts across training and validation")
            for split in ("training","validation"):
                forbidden.update(map(int,source[split]))
        protocol.update(front_artifact=str(artifact),front_sha256=frozen,frozen_thresholds=dict(head.thresholds),
                        base_bundle_sha256=base.bundle_sha256,
                        base_checkpoint_sha256=base.checkpoint_sha256,outline_sha256=base.outline_sha256,
                        excluded_fitted_or_previously_opened_seeds=sorted(forbidden))
    scans=inventory([root/p for p in args.data],[root/p for p in args.fit_data],args.task,forbidden)
    blind_seeds=[s for split,s,_ in scans if split=="blind"]
    if not args.audit_only and not blind_seeds:
        raise ValueError("No independent blind episode")
    if args.audit_only and all(split=="blind" for split,_,_ in scans):
        raise ValueError("Audit-only mode requires training or validation scenes")
    out.mkdir(parents=True,exist_ok=True)
    protocol.update(blind_layout_seeds=blind_seeds,opened_blind_labels=False,historical_sort_probe_excluded=args.task=="sort")
    write_json(out/"protocol.json",protocol)
    audit=Audit()
    rows=[]
    for split,seed,path in scans:
        if args.audit_only and split=="blind":
            continue
        if split=="blind" and not protocol["opened_blind_labels"]:
            protocol["opened_blind_labels"]=True
            write_json(out/"protocol.json",protocol)
        try:
            scene=unpack_scene(path,args.task,seed,split)
            audit.add(path,split,seed,args.task,scene)
            if split=="blind" and not args.audit_only:
                rows.extend(score_rows(base,head,scene,seed,path,args.batch_size))
        except (ValueError,KeyError) as exc:
            audit.issues.append(f"{path} [{split} seed {seed}]: {exc}")
    write_json(out/"data_audit.json",audit.report())
    if audit.issues:
        raise ValueError(f"Visual data audit failed; inspect {out/'data_audit.json'}")
    if args.audit_only:
        return out
    if digest(root/args.artifact)!=protocol["front_sha256"] or digest(root/args.bundle)!=base.bundle_sha256:
        raise ValueError("The published visual sources changed during scoring")
    with (out/"blind_predictions.jsonl").open("x",encoding="utf8") as detail:
        for row in rows:
            print(json.dumps(row,allow_nan=False),file=detail)
    with (out/"blind_failures.jsonl").open("x",encoding="utf8") as detail:
        for row in rows:
            reasons={}
            for key in ("old","new"):
                if row["visibility"]=="hidden" and row[key+"_accepted"]:
                    reasons[key]="accepted_fully_hidden"
                elif row["visibility"]=="clear" and not row[key+"_accepted"]:
                    reasons[key]="rejected_clear"
                elif row["visibility"]=="clear" and row[key+"_error_mm"]>20:
                    reasons[key]="accepted_clear_error_over_20mm"
            if reasons:
                print(json.dumps(dict(reasons=reasons,**row),allow_nan=False),file=detail)
    comparisons=source_comparison(rows)
    write_json(out/"blind_report.json",dict(task=args.task,episodes=comparisons["completed_natural_episodes"],
        independent_layouts_total=len(blind_seeds),color_exposures=len(rows),
        predictions_sha256=digest(out/"blind_predictions.jsonl"),blind_layout_seeds=blind_seeds,
        **comparisons,deployed_breakdown=deployed_breakdown(rows)))
    if args.sort_regression is not None:
        sort_regression(root/args.sort_regression,base,head,out)
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--task",choices=("lift","stack","sort"),required=True)
    p.add_argument("--data",action="append",type=Path,required=True,help="One or more task roots containing independent blind shards.")
    p.add_argument("--fit-data",action="append",type=Path,default=[],help="Extra training/validation roots. Their blind IDs are reserved.")
    p.add_argument("--prior-protocol",action="append",type=Path,default=[],help="Additional prior blind layout_seeds to exclude.")
    p.add_argument("--bundle",type=Path)
    p.add_argument("--artifact",type=Path)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sort-regression",type=Path,help="Separate previously inspected 67100000 RGB/arm/q probe")
    p.add_argument("--audit-only",action="store_true",help="Inspect training/validation data; register blind IDs without opening blind labels.")
    print(run(p.parse_args(argv)),flush=True)


if __name__=="__main__":
    main()
