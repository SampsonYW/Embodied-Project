import numpy as np
import pytest
import torch

from embodied_project.strategies.metric_contact import wrist_audit as audit


def test_validation_never_inventories_blind_and_layouts_cannot_cross_partitions(tmp_path):
    for split,seed in (("training",1),("validation",2),("blind",3)):
        out=tmp_path/split
        out.mkdir()
        if split=="blind":
            (out/"scene-0000000003.npz").write_bytes(b"sealed blind file")
        else:
            np.savez(out/f"scene-{seed:010d}.npz",split=split,seed=[seed])
    lineage=dict(training=[100],validation=[101])
    scenes=audit.inventory([tmp_path],"validation","sort",lineage)
    assert [seed for seed,_ in scenes]==[2]
    with pytest.raises(ValueError,match="Previously fitted"):
        audit.inventory([tmp_path],"validation","sort",dict(training=[2],validation=[]))
    np.savez(tmp_path/"validation/duplicate.npz",split="validation",seed=[1])
    with pytest.raises(ValueError,match="Duplicate layout"):
        audit.inventory([tmp_path],"validation","sort",lineage)


def test_active_arm_and_color_and_published_probability_threshold_without_oracle_filtering():
    class Sensor:
        task="sort"
        def encode_views(self,rgb):
            return rgb
        def wrist_encoded(self,rgb,q,arm):
            assert np.all(rgb[:,0,0,0]==(9 if arm=="left" else 14))
            assert len(q)==len(rgb)
            key="red" if arm=="right" else "green"
            return {key:(torch.tensor(np.tile([0.,0.,.010],(len(q),1))),torch.full((len(q),),.5))}
    rgb=np.zeros((4,2,3,96,128),np.uint8)
    rgb[:,0,0]=9
    rgb[:,1,0]=14
    vis=np.zeros((4,2,2),bool)
    vis[0,1,0]=True
    vis[1,0,1]=True
    area=np.zeros((4,2,2))
    area[0,1,0]=10.
    area[1,0,1]=8.
    area[2,1,0]=.25
    packet=dict(rgb=rgb,q=np.zeros((4,2,6)),phase=np.array([2,3,3,2]),active=np.array([1,0,1,0]),
                rel=np.zeros((4,2,2,3)),vis=vis,area=area,ticks=np.arange(4),step=np.arange(4),strength=np.ones(4),
                mode="deployed",retries=None)
    rows=list(audit.rows(Sensor(),packet,17,"scene.npz",2,[2,3]))
    assert len(rows)==4 and {(r["arm"],r["color"]) for r in rows}=={("right","red"),("left","green")}
    assert all(r["predicted_visible"] for r in rows)
    groups=audit.summary(rows)
    red_close=next(g for g in groups if (g["arm"],g["stage"],g["strength"],g["roll_in"])==("right","close",1.,"deployed"))
    assert red_close["clear_xyz_error"]["p90_mm"]==pytest.approx(10)
    green_close=next(g for g in groups if (g["arm"],g["stage"],g["strength"],g["roll_in"])==("left","close",1.,"deployed"))
    assert green_close["hidden_false_visible"]["false_positive_frames"]==1
    assert green_close["clear_xyz_error"]["median_mm"] is None
