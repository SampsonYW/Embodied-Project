import json

import numpy as np
import pytest
import torch

from embodied_project.strategies.metric_contact import front_audit as audit
from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
from embodied_project.strategies.tabletop.geometry import kinematics


def samples():
    sources=["reference","robot","prop_box","prop_box","revealed"]
    declared=["clear","hidden","partial","clear","clear"]
    n=len(sources)
    posed=np.tile(np.eye(4),(n,1,1,1))
    q=np.tile([.1,.1,.1,0,0,.2],(n,1,1))
    fk=kinematics("right").gripper(q[0,0])
    rel=np.full((n,1,1,3),.003)
    posed[:,:,:3,3]=fk[:3,3]+fk[:3,:3]@(pad_midpoint_in_gripper(q[0,0,5])+rel[0,0,0])
    front=np.zeros((n,3,96,128),np.uint8)
    front[:,0,0,0]=[1,2,3,4,1]
    m=np.zeros((n,1,96,128),np.uint8)
    m[[0,3,4],0,0,:10]=1
    return dict(format=audit.METRIC,task="lift",roll_in="paired_front_occlusion",split="validation",
        colors=["red"],arms=["right"],seed=np.full(n,6),step=np.arange(n),phase_tick=np.arange(n),
        phase=np.full(n,-5),strength=np.zeros(n),active_arm=[-1,1,-1,-1,-1],
        q=q,front=front,wrist=front[:,None],front_xy=posed[...,:2,3],wrist_rel=rel,
        gripper_rotation=np.tile(fk[:3,:3],(n,1,1,1)),visible=np.ones((n,1,1)),
        front_mask_bits=np.packbits(m,axis=-1),front_area_px=np.array([[10],[0],[.25],[10],[10.]]),
        front_visible=m.any((-1,-2)),cube_shape_ids=[7],cube_entity_ids=[19],
        visibility_schema="zbuffer_cube_entity_and_shape_half_pixel_v1",cube_world_pose_m=posed,
        occlusion_source=sources,occlusion_variant=["reference","robot_pose","prop_edge","prop_side_control","revealed"],
        occlusion_target=np.zeros(n,dtype=int),occlusion_pair_id=np.zeros(n,dtype=int),
        occlusion_arm=[-1,1,-1,-1,-1],prop_present=[0,0,1,1,0],prop_front_area_px=[0.,0.,4.,3.,0.],
        reference_area_px=np.full(n,10.),occluder_pose_m=np.tile(np.eye(4),(n,1,1)),target_evidence=declared,
        episode_steps=0,episode_success=-1,physics_step=np.zeros(n,dtype=int),contacts_valid=False)


def test_static_occlusion_pressure_uses_realized_evidence_and_one_layout_per_target(tmp_path):
    path=tmp_path/"scene.npz"
    np.savez(path,**samples())
    scene=audit.unpack_scene(path,"lift",6,"validation")
    a=audit.Audit()
    a.add(path,"validation",6,"lift",scene)
    report=json.loads(json.dumps(a.report(),allow_nan=False))
    assert report["rollin_episodes"]==[] and len(report["controlled_pairs"])==1
    assert report["controlled_pairs"][0]["intervention_counts"]=={
        "robot_arm":{"hidden":1,"partial":0,"clear":0},"additional_object":{"hidden":0,"partial":1,"clear":1}}
    assert {r["labels"] for r in report["repeated_inputs"]}=={"deliberate_reference_reexposure"}
    xy=scene["xy"][:,0]
    class Old:
        task="lift"
        def encode_views(self,x):
            return x
        def front_encoded(self,x,colors):
            return {"red":torch.as_tensor(xy)}
    class New:
        def predict_encoded(self,x,colors):
            assert x.shape == (len(xy),96,128,3) and tuple(colors) == ("red",)
            p=np.array([.99,.01,.6,.98,.99])
            return {"red":(xy,p,p>.5)}
    scores=list(audit.score_rows(Old(),New(),scene,6,path,8))
    assert all(r["episode_success"] is None for r in scores)
    natural=dict(scores[0],seed=25,source_family="natural_rollout",intervention_target=False,
                 stage="initial",roll_in="nominal",episode_success=1)
    out=audit.source_comparison(scores+[natural])
    assert out["natural_layouts"]==out["completed_natural_episodes"]==out["controlled_layouts"]==1
    assert out["paired_summary"][0]["new"]["hidden_false_localization"]["denominator"]==0
    assert out["controlled_by_source"]["robot_arm"]["paired_summary"][0]["new"]["hidden_false_localization"]["denominator"]==1
    assert out["controlled_by_source"]["additional_object"]["target_exposures"]==2
    results={r["source_family"]:r for r in out["controlled_clear_hidden_clear"]}
    assert results["robot_arm"]["new_fully_correct_layouts"]==1 and results["robot_arm"]["old_fully_correct_layouts"]==0
    assert results["additional_object"]["clear_hidden_clear_layouts"]==0
    json.dumps(out,allow_nan=False)


@pytest.mark.parametrize(("change","error"),[("cube","True cube world pose"),("declared","target visibility"),
    ("reveal","reproduce reference"),("outcome","no claimed control outcome"),("side","prop side control")])
def test_paired_audit_detects_render_labels_trajectory_and_pose_corruption(tmp_path,change,error):
    path=tmp_path/"scene.npz"
    d=samples()
    if change=="cube":
        d["cube_world_pose_m"][1,0,2,3]+=.01
    elif change=="declared":
        d["target_evidence"][1]="partial"
    elif change=="reveal":
        d["front_mask_bits"][-1,0,1]=d["front_mask_bits"][-1,0,0]
        d["front_mask_bits"][-1,0,0]=0
    elif change=="outcome":
        d["episode_steps"]=9
    else:
        d["prop_front_area_px"][3]=.25
    np.savez(path,**d)
    with pytest.raises(ValueError,match=error):
        audit.unpack_scene(path,"lift",6,"validation")


def test_past_blind_layout_stays_reserved_when_scoring_separate_fixed_layouts(tmp_path):
    roots=[tmp_path/k for k in ("archive","fresh")]
    for root,seed in zip(roots,(6,12)):
        (root/"blind").mkdir(parents=True)
        np.savez(root/"blind"/f"scene-{seed:010d}.npz",split="blind",seed=[seed])
    assert [i for _,i,_ in audit.inventory([roots[1]],[roots[0]],"lift")]==[12]
    np.savez(roots[1]/"blind"/"scene-0000000006.npz",split="blind",seed=[6])
    with pytest.raises(ValueError,match="Duplicate episode"):
        audit.inventory([roots[1]],[roots[0]],"lift")
