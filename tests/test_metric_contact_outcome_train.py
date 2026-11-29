import json
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import outcome_gradient as pg, outcome_train, policy
from embodied_project.strategies.neural_contact.sac import actor_hash


class GroupPool:
    def __init__(self, *args, **kwargs):
        self.batch = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    @torch.no_grad()
    def map(self, fn, jobs):
        self.batch += 1
        groups = []
        for version, state, layout, seeds in jobs:
            actor, group = policy.LocalActor(), []
            actor.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
            for i, seed in enumerate(seeds):
                n = i+1
                obs = torch.ones(n, policy.HISTORY, policy.FRAME_SIZE) * (layout%3)
                _, raw, old = pg.draw_action(actor, obs, torch.Generator().manual_seed(seed))
                win = self.batch == 1 and i == 0
                row = dict(seed=layout, actor_version=version, action_seed=seed, success=win, steps=8+n,
                           decisions=n, partial=False, close_to_lift=None, lift_handoff=None, stage_events={},
                           planner_rejection=None, final_stable=True, final_robot_contact=False,
                           final_red_in_target=win, final_green_in_target=win)
                group.append(dict(row=row, windows=obs.numpy(), latents=raw.numpy(), old_logp=old.numpy()))
            groups.append(group)
        return groups


class ContactOutcomeTests(unittest.TestCase):
    def test_discrepant_batched_rows_are_checked_and_scored_at_the_collection_shape(self):
        class ShapeSensitive(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.125))
                self.calls = []

            def distribution(self, obs):
                self.calls.append((len(obs), self.training, torch.is_inference_mode_enabled()))
                mean = self.weight + obs[:, 0, :6] * .01
                if len(obs) > 1:
                    mean = mean + (obs[:, 0, :1] > 0) * .03
                return mean, torch.full_like(mean, -2.5)

        actor = ShapeSensitive().eval()
        opt = torch.optim.SGD(actor.parameters(), lr=.001)
        obs = torch.zeros(3, policy.HISTORY, policy.FRAME_SIZE)
        obs[1, :, 0] = 1
        with torch.inference_mode():
            raw = torch.full((3, 6), .18)
            expected = torch.cat([pg.log_probability(actor, w[None], z[None]) for w, z in zip(obs, raw)])
        groups = [[dict(row={"success": win}, windows=obs[part].numpy(), latents=raw[part].numpy(), old_logp=expected[part].numpy())
                   for win, part in ((True, slice(0, 2)), (False, slice(2, 3)))]]
        actor.calls.clear()
        actor.train()
        report = outcome_train.update(actor, opt, groups, .02)
        self.assertTrue(actor.training)
        self.assertTrue(report["updated"])
        self.assertEqual(report["single_logp_rechecks"], 1)
        self.assertGreater(report["batched_logp_max_error"], .002)
        self.assertEqual(report["old_logp_max_error"], 0.)
        self.assertIn((1, False, True), actor.calls)
        self.assertIn((1, True, False), actor.calls)

    def test_tf32_is_disabled_for_both_cuda_backends(self):
        before = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            self.assertEqual(pg.configure_precision(), dict(float32_matmul_precision="highest", cuda_matmul_allow_tf32=False,
                                                           cudnn_allow_tf32=False))
        finally:
            torch.set_float32_matmul_precision(before[0])
            torch.backends.cuda.matmul.allow_tf32 = before[1]
            torch.backends.cudnn.allow_tf32 = before[2]

    def test_samples_follow_the_bc_law_including_the_continuous_gripper(self):
        torch.manual_seed(68)
        actor = policy.LocalActor()
        obs = torch.randn(19, policy.HISTORY, policy.FRAME_SIZE)
        torch.manual_seed(82)
        native, native_logp = actor.sample(obs)
        action, latent, logp = pg.draw_action(actor, obs, torch.Generator().manual_seed(82))
        torch.testing.assert_close(action, native)
        self.assertEqual(len(torch.unique(action[:, 5])), 19)
        log_jacobian = 2 * (log(2.) - latent - F.softplus(-2 * latent))
        torch.testing.assert_close(logp - log_jacobian.sum(-1), native_logp)
        torch.testing.assert_close(pg.log_probability(actor, obs, latent), logp)
        self.assertFalse(latent.requires_grad or action.requires_grad)
        mean, log_std = actor.distribution(obs)
        actual, = torch.autograd.grad(logp.sum(), actor.mean.bias)
        torch.testing.assert_close(actual, ((latent - mean) / log_std.exp().square()).sum(0))
        torch.testing.assert_close(actor(obs), mean.tanh())

    def test_both_tasks_publish_only_terminal_updates_and_keep_the_second_tied_batch_fixed(self):
        for task in ("lift", "sort"):
            with self.subTest(task=task), TemporaryDirectory() as tmp:
                root = Path(tmp)
                planner = root / f"configs/policies/{task}.json"
                planner.parent.mkdir(parents=True)
                planner.write_text("{}")
                vision, bc = root/"vision.json", root/"bc.pt"
                vision.write_text("{}")
                (root/"protocol.json").write_text("{}")
                actor = policy.LocalActor()
                policy.save_actor(bc, actor, task=task, stage="metric_physical_bc", vision=vision.name,
                                  vision_sha256=digest(vision), planner_sha256=digest(planner))
                args = SimpleNamespace(root=root, bc=bc, output=root/"run", task=task, workers=1, device="cpu",
                    collector_device="cpu", batches=2, layouts_per_batch=2, group_size=2, seed_start=40,
                    seed_span=24, seed=5, lr=.003, max_kl=1e-4, checkpoint_every=1, exclude_protocol=[], strength_mix="0,1,1")
                with (patch.object(outcome_train.evaluate, "check_excluded"),
                      patch.object(outcome_train, "ProcessPoolExecutor", GroupPool)):
                    summary = json.loads(outcome_train.train(args).read_bytes())
                metrics = [json.loads(s) for s in (args.output/"metrics.jsonl").read_bytes().splitlines()]
                self.assertEqual(json.loads((args.output/"config.json").read_bytes())["strength_mix"], [0,1,1])
                self.assertTrue(all(m["layouts_by_strength"] == [0,1,1] for m in metrics))
                episodes = [json.loads(s) for s in (args.output/"episodes.jsonl").read_bytes().splitlines()]
                self.assertEqual((summary["episodes"], summary["optimizer_updates"], summary["successes"]), (8, 1, 2))
                self.assertEqual((metrics[0]["mixed_groups"], metrics[1]["mixed_groups"]), (2, 0))
                self.assertTrue(0 < metrics[0]["post_update_kl"] <= args.max_kl)
                self.assertEqual(metrics[1]["weights_sha256"], metrics[0]["weights_sha256"])
                self.assertTrue(all(e["terminal_reward"] == e["success"] for e in episodes))
                self.assertEqual([e["leave_one_out_advantage"] for e in episodes], [1,-1,1,-1,0,0,0,0])
                last = summary["checkpoints"]["final"]
                saved, meta = policy.load_actor(args.output/last["file"], task=task)
                self.assertEqual((meta["stage"], meta["parent_sha256"]), ("outcome_rloo", digest(bc)))
                self.assertEqual(last["weights_sha256"], actor_hash(saved))
                self.assertNotEqual(last["weights_sha256"], actor_hash(actor))

    def test_zero_decision_groups_count_as_complete_and_stale_scores_fail(self):
        actor = policy.LocalActor()
        opt = torch.optim.Adam(actor.parameters(), lr=1e-4)
        obs = torch.zeros(0, policy.HISTORY, policy.FRAME_SIZE)
        zero = dict(row={"success":False}, windows=obs.numpy(), latents=np.zeros((0, 6), np.float32),
                    old_logp=np.zeros(0, np.float32))
        self.assertFalse(outcome_train.update(actor, opt, [[zero, zero]], .02)["updated"])
        with torch.no_grad():
            obs = torch.zeros(1, policy.HISTORY, policy.FRAME_SIZE)
            _, raw, score = pg.draw_action(actor, obs)
        stale = dict(row={"success":False}, windows=obs.numpy(), latents=raw.numpy(), old_logp=(score+1).numpy())
        with self.assertRaises(AssertionError):
            outcome_train.update(actor, opt, [[stale, stale]], .02)

    def test_sort_continues_legacy_then_restores_moments_and_excludes_all_ancestor_domains(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            planner = root/"configs/policies/sort.json"
            planner.parent.mkdir(parents=True)
            planner.write_text("{}")
            vision, bc, nominal = root/"vision.json", root/"bc.pt", root/"nominal.pt"
            vision.write_text("{}")
            (root/"protocol.json").write_text("{}")
            options = dict(task="sort", vision=vision.name, vision_sha256=digest(vision), planner_sha256=digest(planner))
            policy.save_actor(bc, policy.LocalActor(), stage="metric_physical_bc", **options)
            policy.save_actor(nominal, policy.LocalActor(), stage="metric_nominal", **options)
            args = SimpleNamespace(root=root, bc=bc, output=root/"old", task="sort", workers=1, device="cpu",
                collector_device="cpu", batches=1, layouts_per_batch=2, group_size=2, seed_start=200,
                seed_span=6, seed=7, lr=.001, max_kl=.01, checkpoint_every=1, exclude_protocol=[])
            with (patch.object(outcome_train.evaluate, "check_excluded"), patch.object(outcome_train, "ProcessPoolExecutor", GroupPool)):
                old = json.loads(outcome_train.train(args).read_bytes())
                old_folder = args.output
                # Match the first-generation runs with only actor and lifetime receipts.
                cfg_path = old_folder/"config.json"
                cfg = json.loads(cfg_path.read_bytes())
                for k in ("optimizer_state_format", "optimizer_initialization", "initial_actor_sha256", "continuation"):
                    cfg.pop(k)
                cfg_path.write_text(json.dumps(cfg))
                old["config_sha256"] = digest(cfg_path)
                (old_folder/old.pop("optimizer_state")["file"]).unlink()
                old.pop("lifetime")
                (old_folder/"summary.json").write_text(json.dumps(old))
                initial = old["checkpoints"]["final"]
                args.continue_from, args.output, args.seed_start, args.lr = old_folder, root/"two", 220, None
                original = outcome_train.update

                def check_fresh(actor, optimizer, *rest):
                    self.assertEqual(actor_hash(actor), initial["weights_sha256"])
                    self.assertFalse(optimizer.state)
                    return original(actor, optimizer, *rest)

                with patch.object(outcome_train, "update", side_effect=check_fresh):
                    second = json.loads(outcome_train.train(args).read_bytes())
                self.assertEqual(second["optimizer_initialization"], "fresh_adam_from_legacy_final")
                self.assertEqual(args.lr,.001)
                self.assertEqual(second["checkpoints"]["initial"]["lifetime"], initial["lifetime"])
                self.assertEqual(second["lifetime"]["optimizer_updates"], 2)
                final = second["checkpoints"]["final"]
                self.assertEqual(policy.load_actor(args.output/final["file"])[1]["parent_sha256"], initial["artifact_sha256"])
                record, domains = outcome_train.evaluate.candidates(bc, nominal, [args.output], "sort", policy.load_actor(bc)[1],
                                                                    names=("initial", "final"))
                self.assertEqual(len(record), 3)
                self.assertEqual((record[-1]["source_bc_sha256"], record[-1]["parent_actor_sha256"]),
                                 (digest(bc), initial["artifact_sha256"]))
                self.assertEqual(set(domains), {(200,6),(220,6)})
                second_folder = args.output
                state_path = args.output / second["optimizer_state"]["file"]
                saved = torch.load(state_path, weights_only=True)["optimizer"]
                self.assertTrue(saved["state"])
                args.continue_from, args.output, args.seed_start = second_folder, root/"three", 240

                def check_restored(actor, optimizer, *rest):
                    self.assertEqual(actor_hash(actor), final["weights_sha256"])
                    restored = optimizer.state_dict()
                    for key, entry in saved["state"].items():
                        for name, value in entry.items():
                            torch.testing.assert_close(restored["state"][key][name], value, atol=0, rtol=0)
                    return original(actor, optimizer, *rest)

                with patch.object(outcome_train, "update", side_effect=check_restored):
                    third = json.loads(outcome_train.train(args).read_bytes())
                self.assertEqual(third["optimizer_initialization"], "restored_adam")
                self.assertEqual(third["lifetime"]["environment_steps"], 3*third["environment_steps"])
                args.continue_from, args.output, args.seed_start = args.output, root/"overlap", 200
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    outcome_train.train(args)
                self.assertFalse(args.output.exists())
                args.continue_from, args.output, args.seed_start = second_folder, root/"corrupt", 260
                with state_path.open("ab") as f:
                    f.write(b"changed")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    outcome_train.train(args)
                self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
