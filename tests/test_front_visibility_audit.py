import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.strategies.metric_contact import front_audit as audit
from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
from embodied_project.strategies.tabletop.geometry import kinematics


def fixture(seed=6,split="validation",legacy=False):
    n=3
    q=np.tile(np.array([.1,.1,.1,0.,0.,.22],np.float32),(n,1))
    tf=kinematics("right").gripper(q[0])
    pad=tf[:3,3]+tf[:3,:3]@pad_midpoint_in_gripper(q[0,5])
    rel=np.array([.005,.003,.01],np.float32)
    xyz=np.tile(pad+tf[:3,:3]@rel,(n,1))
    mask=np.zeros((n,96,128),np.uint8)
    mask[0,0,:8]=1
    fg=mask.any((1,2)).astype(np.uint8)
    front=np.zeros((n,3,96,128),np.uint8)
    front[:,0,0,0]=[0,1,2]
    area=np.array([8.1,.25,0.],np.float32)
    parts=dict(format=audit.LEGACY if legacy else audit.METRIC,task="lift",split=split,
               seed=np.full(n,seed,np.int64),strength=np.full(n,(0,.55,1)[seed%3],np.float32),
               front=front,phase=np.array([-1,2,3]),step=np.array([0,58,74]),phase_tick=np.array([0,12,8]))
    if legacy:
        return dict(**parts,wrist=front,q=q,front_xy=xyz[:,:2],wrist_rel=np.tile(rel,(n,1)),
                    front_red_area_px=area,front_visible=fg,front_mask_bits=np.packbits(mask,axis=-1),
                    front_red_pixels=mask.sum((-2,-1)),visible=fg,gripper_rotation=np.tile(tf[:3,:3],(n,1,1)),
                    cube_world=xyz,pad_mid_world=np.tile(pad,(n,1)))
    return dict(**parts,wrist=front[:,None],q=q[:,None],front_xy=xyz[:,None,:2],wrist_rel=np.tile(rel,(n,1,1,1)),
                front_visible=fg[:,None],front_area_px=area[:,None],visible=fg[:,None,None],
                front_mask_bits=np.packbits(mask[:,None],axis=-1),arms=["right"],colors=["red"],
                cube_entity_ids=[13],cube_shape_ids=[19],visibility_schema="zbuffer_cube_entity_and_shape_half_pixel_v1",
                active_arm=[-1,1,1],gripper_rotation=np.tile(tf[:3,:3],(n,1,1,1)))


@pytest.mark.parametrize("legacy",[False,True])
def test_masks_coordinates_partial_coverage_and_pose_are_checked(tmp_path,legacy):
    p=tmp_path/"scene.npz"
    data=fixture(legacy=legacy)
    np.savez(p,**data)
    values=audit.unpack_scene(p,"lift",6)
    assert list(audit.regime(values["visible"],values["area"])[:,0])==["clear","partial","hidden"]
    assert max(values["pose_errors"])<.0001
    data["front_visible"][2]=1
    np.savez(p,**data)
    with pytest.raises(ValueError,match="visibility"):
        audit.unpack_scene(p,"lift",6)
    data=fixture(legacy=legacy)
    data["wrist_rel"]+=.15
    np.savez(p,**data)
    with pytest.raises(ValueError,match="disagree"):
        audit.unpack_scene(p,"lift",6)


def test_audit_only_never_reads_blind_labels_and_fails_on_duplicate_seed(tmp_path):
    for split,seed in (("training",2),("blind",3)):
        p=tmp_path/split/f"scene-{seed:010d}.npz"
        p.parent.mkdir()
        values=fixture(seed=seed,split=split) if split=="training" else dict(split=split,seed=np.array([seed]))
        np.savez(p,**values)
    args=SimpleNamespace(root=tmp_path,output="report",task="lift",prior_protocol=[],data=[tmp_path],
                         fit_data=[],audit_only=True,batch_size=2,bundle=None,artifact=None,sort_regression=None)
    audit.run(args)
    report=json.loads((tmp_path/"report/data_audit.json").read_bytes())
    assert report["complete"] and [x["split"] for x in report["shards"]]==["training"]
    with pytest.raises(ValueError,match="Opened or fitted"):
        audit.inventory([tmp_path],[],"lift",{3})
    np.savez(tmp_path/"blind/duplicate.npz",split="blind",seed=[2])
    with pytest.raises(ValueError,match="Duplicate episode"):
        audit.inventory([tmp_path],[],"lift")


def test_false_localization_partial_recall_and_selective_error_have_separate_denominators(tmp_path):
    p=tmp_path/"s.npz"
    np.savez(p,**fixture())
    view=audit.unpack_scene(p,"lift",6)
    gt=view["xy"][:,0]
    class Old:
        task="lift"
        def encode_views(self,rgb):
            assert rgb.shape==(3,96,128,3)
            return rgb
        def front_encoded(self,view,colors):
            return {"red":torch.tensor(gt+.010)}
    class New:
        def predict_encoded(self,encoded,colors):
            assert encoded.shape == (3,96,128,3)
            return {"red":(gt.copy(),np.array([.95,.60,.02]),np.array([True,True,False]))}
    rows=list(audit.score_rows(Old(),New(),view,6,p,3))
    assert rows[0]["mask_touches_edge"] and rows[2]["new_xy_m"] is None
    summary=audit.summaries(rows)[0]
    assert summary["old"]["hidden_false_localization"]["rate"]==1.
    assert summary["new"]["hidden_false_localization"]["rate"]==0.
    assert summary["new"]["clear_and_within_10mm"]=={"denominator":1,"numerator":1,"rate":1.}
    assert summary["new"]["partial_acceptance"]["denominator"]==1
    assert summary["episode_balanced_paired"]["clear_recall"]["episodes"]==1
    check=audit.Audit()
    check.add(p,"training",6,"lift",view)
    check.add(p,"blind",9,"lift",view)
    assert not check.report()["complete"] and check.duplicates[0]["crosses_split"]


def test_deployed_idle_and_terminal_do_not_disappear_or_splice_scenes(tmp_path):
    p=tmp_path/"scene-0000000006.npz"
    d=fixture()
    d.update(roll_in="deployed",phase=[-1,-4,-3],phase_tick=[0,-1,0],active_arm=[-1,-1,-1],
             executed_phase=[0,-1,-1],executed_phase_tick=[0,-1,-1],executed_arm=[1,-1,-1],
             retries_by_arm=np.array([[0],[1],[1]],np.int16),terminal_frame=[0,0,1],episode_success=0)
    np.savez(p,**d)
    scene=audit.unpack_scene(p,"lift",6,"validation")
    assert audit.stage_name(9,"deployed")=="clearance" and audit.stage_name(9,"nominal")=="hold"
    assert [audit.stage_name(i,"deployed") for i in scene["phase"]]==["initial","scripted_idle","terminal"]
    with pytest.raises(ValueError,match="split or seed"):
        audit.unpack_scene(p,"lift",6,"training")
    with pytest.raises(ValueError,match="split or seed"):
        audit.unpack_scene(p,"lift",7,"validation")
    d["terminal_frame"]=[0,1,0]
    np.savez(p,**d)
    with pytest.raises(ValueError,match="terminal"):
        audit.unpack_scene(p,"lift",6,"validation")
