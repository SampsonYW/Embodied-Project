"""Validate controlled occluder sweeps and compare the same target before and after concealment."""

from collections import defaultdict

import numpy as np


ROLL_IN="paired_front_occlusion"
PROPS={"prop_box","prop_capsule","prop_sphere"}
BOOKENDS={"reference","revealed"}
SOURCES=PROPS|BOOKENDS|{"robot"}


def family(source):
    if source in PROPS:
        return "additional_object"
    if source=="robot":
        return "robot_arm"
    if source in BOOKENDS:
        return "controlled_reference_or_reveal"
    return "natural_rollout"


def proper_pose(poses):
    rotation=poses[...,:3,:3]
    return (np.isfinite(poses).all() and np.allclose(poses[...,3,:],[0,0,0,1],atol=1e-6) and
            np.allclose(rotation.swapaxes(-2,-1)@rotation,np.eye(3),atol=1e-3) and
            np.allclose(np.linalg.det(rotation),1,atol=.001))


def audit_pair(z,front,q,xy,areas,masks,visibility,step,tick):
    n,colors=areas.shape
    occluder=z["occlusion_source"].astype(str)
    variant=z["occlusion_variant"].astype(str)
    target,pair,arm=(z[k] for k in ("occlusion_target","occlusion_pair_id","occlusion_arm"))
    declared=z["target_evidence"].astype(str)
    ref_area=z["reference_area_px"]
    prop,p_area=z["prop_present"],z["prop_front_area_px"]
    prop_pose,cubes=z["occluder_pose_m"],z["cube_world_pose_m"]
    if (masks is None or any(a.shape!=(n,) for a in (occluder,variant,target,pair,arm,declared,ref_area,prop,p_area))
            or any(a.dtype.kind not in "iu" for a in (target,pair,arm))
            or cubes.shape!=(n,colors,4,4) or prop_pose.shape!=(n,4,4)
            or not np.isin(occluder,list(SOURCES)).all() or np.any((target<0)|(target>=colors)) or np.any(pair!=target)
            or not np.isin(prop,(0,1)).all() or not np.array_equal(prop.astype(bool),np.isin(occluder,list(PROPS)))
            or not np.isin(arm[occluder=="robot"],(0,1)).all() or np.any(arm[occluder!="robot"]!=-1)
            or not np.isfinite(ref_area).all() or np.any(ref_area<0) or not np.isfinite(p_area).all() or np.any(p_area<0)
            or np.any(p_area[~prop.astype(bool)]!=0) or not np.array_equal(arm,z["active_arm"])
            or not np.array_equal(np.unique(target),np.arange(colors))):
        raise ValueError("Invalid controlled occlusion source, target, instance geometry or paired metadata")
    physics_step=z["physics_step"]
    if (int(z["episode_steps"].item())!=0 or int(z["episode_success"].item())!=-1
            or physics_step.shape!=(n,) or np.any(physics_step!=0) or not np.array_equal(z["phase"],np.full(n,-5))
            or not np.array_equal(step,tick) or not np.array_equal(step,np.arange(n))
            or ("contacts_valid" in z and np.asarray(z["contacts_valid"]).any())
            or any(k in z and np.asarray(z[k]).any() for k in ("terminated","truncated"))):
        raise ValueError("Controlled exposures must describe a static scene, with no claimed control outcome")
    if not proper_pose(cubes) or not np.allclose(cubes,cubes[0],atol=1e-5,rtol=0) or not np.allclose(
            cubes[...,:2,3],xy,atol=1e-5,rtol=0):
        raise ValueError("True cube world pose or supervised front XY changed in a controlled occlusion sweep")
    present=prop.astype(bool)
    if present.any() and not proper_pose(prop_pose[present]):
        raise ValueError("Invalid pose for a present 3D occluder")
    if not np.array_equal(declared,visibility[np.arange(n),target]):
        raise ValueError("Declared target visibility does not match the rendered coverage")
    side=variant=="prop_side_control"
    if np.any(side&(~present|(p_area<1.)|(declared!="clear"))):
        raise ValueError("A prop side control must keep both the occluder and the target visible")
    checks=[]
    for idx in np.unique(pair):
        group=np.flatnonzero(pair==idx)
        sources=occluder[group]
        first,last=group[0],group[-1]
        if (len(group)<3 or sources[0]!="reference" or sources[-1]!="revealed" or
                np.count_nonzero(sources=="reference")!=1 or np.count_nonzero(sources=="revealed")!=1):
            raise ValueError("A controlled target needs ordered reference, intervention and reveal exposures")
        if (not np.allclose(ref_area[group],areas[first,idx],rtol=0,atol=.001) or
                not np.allclose(q[first],q[last],rtol=0,atol=1e-5) or not np.array_equal(masks[first],masks[last]) or
                not np.allclose(areas[first],areas[last],rtol=0,atol=.001)):
            raise ValueError("The revealed scene does not reproduce reference joints, front masks and covered areas")
        counts={}
        for name in ("robot_arm","additional_object"):
            middle=[i for i in group[1:-1] if family(occluder[i])==name]
            counts[name]={key:int(sum(visibility[i,idx]==key for i in middle)) for key in ("hidden","partial","clear")}
        checks.append(dict(pair_id=int(idx),reference_class=str(declared[first]),reveal_class=str(declared[last]),
            reference_area_px=float(ref_area[first]),intervention_counts=counts,
            reference_reveal_rgb_mae_0_255=float(np.abs(front[first].astype(np.int16)-front[last].astype(np.int16)).mean())))
    return dict(occluder=occluder,variant=variant,pair=pair,target=target,arm=arm,prop_area=p_area,checks=checks)


def paired_recovery(rows):
    by_pair=defaultdict(list)
    for r in rows:
        if r.get("intervention_target"):
            by_pair[(r["seed"],r["occlusion_pair_id"],r["color"])].append(r)
    by_source=defaultdict(list)
    for (seed,_,color),g in by_pair.items():
        ref=next(row for row in g if row["occlusion_source"]=="reference")
        reveal=next(row for row in g if row["occlusion_source"]=="revealed")
        for name in ("robot_arm","additional_object"):
            interventions=[r for r in g if r["source_family"]==name]
            if not interventions:
                continue
            hidden=[r for r in interventions if r["visibility"]=="hidden"]
            eligible=ref["visibility"]=="clear" and reveal["visibility"]=="clear" and bool(hidden)
            by_source[(name,color)].append(dict(seed=seed,has_hidden=bool(hidden),eligible=eligible,
                **{m:bool(eligible and ref[m+"_accepted"] and reveal[m+"_accepted"]
                          and all(not r[m+"_accepted"] for r in hidden)) for m in ("old","new")}))
    return [dict(source_family=k[0],color=k[1],attempted_layouts=len({r["seed"] for r in g}),
                 layouts_with_rendered_hidden=len({r["seed"] for r in g if r["has_hidden"]}),
                 clear_hidden_clear_layouts=len({r["seed"] for r in g if r["eligible"]}),
                 old_fully_correct_layouts=len({r["seed"] for r in g if r["old"]}),
                 new_fully_correct_layouts=len({r["seed"] for r in g if r["new"]})) for k,g in sorted(by_source.items())]
