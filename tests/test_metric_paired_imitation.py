import unittest
from types import SimpleNamespace

import numpy as np

from embodied_project.strategies.metric_contact import paired_imitation as paired


class PairedImitationTests(unittest.TestCase):
    def test_selection_requires_a_course_rescue_and_a_supported_executed_delta(self):
        won = dict(success=True, verified_success=True, observed_rows=3, nonzero_ticks_by_axis=[1,0,0,0,0,0])
        lost = dict(won, success=False, verified_success=False)
        self.assertEqual(paired.choose(won,won),"nominal")
        self.assertEqual(paired.choose(lost,won),"rescue")
        self.assertEqual(paired.choose(dict(won,verified_success=False),won),"unused")
        self.assertEqual(paired.choose(lost,dict(won,verified_success=False)),"unused")
        self.assertEqual(paired.choose(lost,dict(won,nonzero_ticks_by_axis=[0]*6)),"unused")

    def test_weights_share_independent_rescues_across_unequal_phase_lengths(self):
        g = dict(seed=np.array([1]*8+[2,3]+[4]*6), rescue=np.array([False]*10+[True]*6),
                 arm=np.zeros(16,dtype=int), phase=np.array([1]*7+[2,1,1]+[1]*2+[2]*4))
        w = paired.sample_weights(g,.5)
        for seed, mass in ((1,1/6),(2,1/6),(3,1/6),(4,.5)):
            self.assertAlmostEqual(w[g["seed"]==seed].sum(),mass)
        for phase in (1,2):
            self.assertAlmostEqual(w[(g["seed"]==4)&(g["phase"]==phase)].sum(),.25)
        repeats = paired.anchor_repetitions(w)
        self.assertTrue(np.all(repeats>=1))
        self.assertAlmostEqual(repeats[g["rescue"]].sum()/repeats.sum(),.5,delta=.01)

    def test_moved_or_repeated_layout_is_rejected(self):
        source=dict(training_seeds=[1,2],validation_seeds=[8,9])
        args=SimpleNamespace(train_count=1,validation_count=None,extra_train=[[3,2]],extra_validation=[[11,1]])
        self.assertEqual(paired.make_splits(args,source), {"train":[1,3,4],"validation":[8,9,11]})
        args.extra_validation=[[2,1]]
        with self.assertRaises(ValueError):
            paired.make_splits(args,source)
        args.extra_validation=[[3,1]]
        with self.assertRaises(ValueError):
            paired.make_splits(args,source)


if __name__ == "__main__":
    unittest.main()
