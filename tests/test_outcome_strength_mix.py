import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

from embodied_project.strategies.control import outcome
from embodied_project.strategies.metric_contact import outcome_train as contact
from embodied_project.strategies.metric_stack import outcome_train as stack


class StrengthMixTests(unittest.TestCase):
    def test_default_preserves_historical_draws_and_rng_state(self):
        for first, span, n in ((19, 53, 32), (20, 31, 30), (21, 2, 2), (22, 1, 1)):
            old, new = np.random.default_rng(45), np.random.default_rng(45)
            original = np.empty(n, dtype=np.int64)
            for offset in range(3):
                view = original[offset::3]
                if len(view):
                    available = len(range(first + offset, first + span, 3))
                    view[:] = first + offset + 3 * old.choice(available, size=len(view), replace=False)
            self.assertEqual(outcome.layout_schedule(first, span, n, new), original.tolist())
            self.assertEqual(old.bit_generator.state, new.bit_generator.state)

    def test_each_batch_meets_physical_strength_quota_at_every_start_residue(self):
        for first in (30, 31, 32):
            for mix in ((1,1,4), (0,0,6), (6,0,0), (0,6,0), (2,2,2)):
                rng = np.random.default_rng(419)
                seeds = outcome.layout_schedule(first, 300, 48, rng, batch_size=6, strength_mix=mix)
                self.assertEqual(len(seeds), len(set(seeds)))
                self.assertTrue(all(first <= s < first + 300 for s in seeds))
                for batch in np.reshape(seeds, (-1, 6)):
                    self.assertEqual(np.bincount(batch % 3, minlength=3).tolist(), list(mix))
                if mix == (2,2,2):
                    self.assertEqual(seeds, outcome.layout_schedule(first, 300, 48, np.random.default_rng(419)))

    def test_invalid_counts_and_insufficient_stratum_capacity_fail(self):
        for mix in ("0,0,0", "1,-1,6", "1,1.5,4", "1,4", (1,True,4), (1,.5,4)):
            with self.assertRaises(ValueError):
                outcome.parse_strength_mix(mix)
        for span, count, width in ((200, 24, 8), (200, 17, 6), (12, 12, 6)):
            with self.assertRaises(ValueError):
                outcome.layout_schedule(9, span, count, np.random.default_rng(5), batch_size=width, strength_mix="1,1,4")

    def test_both_trainer_clis_accept_the_explicit_mix_and_keep_legacy_default(self):
        for module, args in ((contact, ["--task", "sort"]), (stack, [])):
            base = args+["--bc", "bc.pt", "--output", "trial"]
            with patch.object(module, "train") as run, redirect_stdout(StringIO()):
                module.main(base)
                self.assertIsNone(run.call_args.args[0].strength_mix)
                module.main(base+["--strength-mix", "1,1,4"])
                self.assertEqual(run.call_args.args[0].strength_mix, (1,1,4))
