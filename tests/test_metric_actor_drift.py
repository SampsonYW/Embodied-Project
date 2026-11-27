import unittest

import numpy as np

from embodied_project.strategies.metric_contact import actor_drift_probe as drift


class DriftTests(unittest.TestCase):
    def test_reuses_layout_and_action_noise_draws_and_rejects_a_different_reset(self):
        class Sampler:
            corrupt=False
            def collect(self,job):
                version,_,seed,action_seed,_,stochastic=job
                self.condition=dict(sha256="original",actuator_seed=72,cubes=np.zeros((2,4,4)).tolist(),
                                    joints=[[float(self.corrupt and version==1)]])
                row=(None,None,0.,None,0.,4)
                return [row],dict(partial=False,censored=0,stochastic=stochastic,decisions=1,seed=seed,action_seed=action_seed)
        probe=drift.Probe.__new__(drift.Probe)
        probe.sampler=Sampler()
        probe.draws,probe.master,probe.weights=2,419,[{},{}]
        probe.actions=lambda *args:None
        rows,_,_=probe.run(22)
        self.assertEqual(len(rows),6)
        sampled={r["mode"]:[x["action_seed"] for x in rows if x["mode"]==r["mode"]] for r in rows if r["stochastic"]}
        self.assertEqual(sampled["bc_stochastic"],sampled["sac_stochastic"])
        self.assertNotEqual(*sampled["bc_stochastic"])
        self.assertTrue(all(r["actuator_seed"]==72 for r in rows))
        probe.sampler.corrupt=True
        with self.assertRaises(AssertionError):
            probe.run(22)

    def test_reconstructs_phase_and_compares_both_policies_on_each_window(self):
        x=np.zeros((2,4,48),dtype=np.float32)
        x[0,-1,38]=1.
        x[1,-1,41]=1.
        x[1,-1,42]=1.
        x[:,-1,47]=1.
        arms,phases=drift.decision_groups(x)
        np.testing.assert_array_equal(arms,[1,0])
        np.testing.assert_array_equal(phases,[1,6])
        data=dict(mode=np.array([0,0]),layout=np.array([2,5]),arm=arms,phase=phases,issued=np.zeros((2,6)))
        for name in ("bc","sac"):
            data[name+"_raw_mean"]=np.zeros((2,6))
            data[name+"_log_std"]=np.full((2,6),-2.)
        data["sac_raw_mean"][1,5]=.4
        ans=drift.stage_actions(data)["bc_deterministic"]
        self.assertAlmostEqual(ans["left:6"]["mean_abs_sac_minus_bc_on_same_window"][5],np.tanh(.4))
        self.assertAlmostEqual(ans["right:1"]["same_window_kl_bc_to_sac"]["mean"],0.)
        self.assertGreater(ans["left:6"]["same_window_kl_bc_to_sac"]["mean"],0.)
        x[0,-1,47]=0.
        with self.assertRaises(ValueError):
            drift.decision_groups(x)

    def test_paired_contrast_clusters_repeated_stochastic_draws_by_layout(self):
        rows=[dict(seed=1,mode="bc",success=True),dict(seed=2,mode="bc",success=False)]
        for seed,outcomes in ((1,[True,False]),(2,[True,True])):
            rows.extend(dict(seed=seed,mode="sac",success=v) for v in outcomes)
        report=drift.contrast(rows,"bc","sac")
        self.assertEqual(report["paired_layouts"],2)
        self.assertAlmostEqual(report["delta_rate"],.25)
        self.assertEqual((report["gained_layouts"],report["lost_layouts"]),(1,1))


if __name__=="__main__":
    unittest.main()
