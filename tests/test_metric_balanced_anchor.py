import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import balanced_anchor as anchor, imitation, policy
from embodied_project.strategies.neural_contact.sac import training_demos
from embodied_project.workspace import write_json


class AnchorTests(unittest.TestCase):
    def test_equalizes_arm_phase_then_layout_and_preserves_every_physical_tick(self):
        group=dict(arm=np.array([1]*12+[0]*2),phase=np.array([1]*11+[6]+[2]*2),
                   seed=np.array([0]*7+[3]*4+[0,8,8]))
        n=anchor.multiplicities(group,419)
        self.assertTrue(np.all(n>=1))
        dist=anchor.distribution(group,n)
        self.assertEqual(len({s["anchor_rows"] for s in dist.values()}),1)
        self.assertTrue(all(s["max_rows_per_layout"]-s["min_rows_per_layout"]<=1 for s in dist.values()))
        np.testing.assert_array_equal(n,anchor.multiplicities(group,419))

    def test_real_cache_roundtrip_into_unmodified_sac_and_source_hash_audit(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            planner=root/"configs"/"policies"/"lift.json"
            planner.parent.mkdir(parents=True)
            planner.write_bytes(b"planner")
            common=dict(task="lift",vision_sha256="a"*64,planner_sha256=digest(planner),camera_stride=2)
            bc=root/"bc.pt"
            policy.save_actor(bc,policy.LocalActor(),stage="metric_physical_bc",vision="vision.json",**common)
            meta=dict(common,action_contract=policy.FORMAT,action_limits_rad=policy.LOCAL_LIMITS.tolist(),
                      training_seeds=[1,2],validation_seeds=[4])
            write_json(root/"protocol.json",meta)
            def rows(ids,phases):
                n=len(ids)
                zeros=np.zeros((n,6),dtype=np.float32)
                return dict(seed=np.array(ids),arm=np.ones(n,dtype=int),phase=np.array(phases),
                            obs=np.arange(n*4*48,dtype=np.float32).reshape(n,4,48),actions=zeros,raw_delta_rad=zeros,
                            measured_rad=zeros,nominal_rad=zeros,issued_rad=zeros)
            groups=dict(train=rows([1,1,1,2,1,2],[1,1,1,1,2,2]),validation=rows([4,4],[1,2]))
            original=root/"initial.npz"
            imitation.data_arrays(original,groups,meta)
            write_json(root/"fit.json",dict(actor_sha256=digest(bc),cache_sha256=digest(original),
                                            protocol_sha256=digest(root/"protocol.json")))
            args=SimpleNamespace(root=root,bc=bc,source=original,output=root/"balanced",seed=32,task="lift",fit=None,protocol=None)
            changed=anchor.run(args)
            with np.load(changed,allow_pickle=False) as data, np.load(original,allow_pickle=False) as src:
                index=data["train_source_row"]
                for name in ("actions","windows","train_seed","train_phase","train_arm","train_issued_rad"):
                    np.testing.assert_array_equal(data[name],src[name][index])
                for key in src.files:
                    if key.startswith("val"):
                        np.testing.assert_array_equal(data[key],src[key])
                self.assertEqual(len(set(index.tolist())),len(src["actions"]))
                result=json.loads(str(data["metadata"].item()))["anchor_reweighting"]
                self.assertEqual(result["source_sha256"],digest(original))
                self.assertAlmostEqual(result["arm_phase"]["right:2"]["after_fraction"],.5)
            _,model_meta=policy.load_actor(bc)
            x,y=training_demos(changed,"cpu",policy_meta=model_meta)
            self.assertEqual((x.shape[0],y.shape[-1]),(len(index),6))
            args.output=root/"rejected"
            with original.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaises(ValueError):
                anchor.run(args)


if __name__=="__main__":
    unittest.main()
