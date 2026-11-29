import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_stack import evaluate, outcome_gradient, outcome_train, policy
from embodied_project.strategies.neural_contact.sac import actor_hash


class RecordedPool:
    """Reproduce the actual action distribution, with specified full-episode outcomes."""
    def __init__(self, *args, **kwargs):
        self.batch = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    @torch.no_grad()
    def map(self, fn, jobs):
        self.batch += 1
        result = []
        for version, weights, layout, seeds in jobs:
            group = []
            actor = policy.LocalActor().eval()
            actor.load_state_dict({k:torch.from_numpy(v) for k, v in weights.items()})
            for i, seed in enumerate(seeds):
                n = 0 if layout % 3 == 0 else i + 1
                obs = torch.ones(n, policy.HISTORY, policy.FRAME_SIZE) * (layout % 3)
                _, xyz, vote, old = outcome_gradient.draw_action(actor, obs, torch.Generator().manual_seed(seed))
                success = n > 0 and self.batch == 1 and i == 0
                row = dict(seed=layout, actor_version=version, action_seed=seed, success=success,
                           steps=10+n, decisions=n, partial=False, final_supported=success, final_xy_m=.007)
                group.append(dict(row=row, windows=obs.numpy(), latents=xyz.numpy(), votes=vote.numpy(), old_logp=old.numpy()))
            result.append(group)
        return result


class StackOutcomeTrainTests(unittest.TestCase):
    def test_unique_seed_schedule_is_balanced_for_nonmultiple_batch_widths(self):
        def sample():
            return outcome_train.layout_schedule(13, 53, 32, np.random.default_rng(2))
        result = sample()
        self.assertEqual(result, sample())
        self.assertEqual(len(set(result)), 32)
        self.assertTrue(all(13 <= s < 66 for s in result))
        for i in range(0, 32, 8):
            counts = np.bincount(np.array(result[i:i+8]) % 3, minlength=3)
            self.assertLessEqual(counts.max() - counts.min(), 1)
        with self.assertRaises(ValueError):
            outcome_train.layout_schedule(1, 3, 4, np.random.default_rng(4))

    def test_just_one_update_tied_next_batch_cannot_drift_and_frozen_reader_accepts_it(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix, vision, bc = root/"prefix.pt", root/"vision.json", root/"bc.pt"
            prefix.write_bytes(b"prefix")
            vision.write_bytes(b"vision")
            (root/"protocol.json").write_text("{}")
            actor = policy.LocalActor()
            policy.save_actor(bc, actor, stage="metric_stack_physical_bc", prefix=prefix.name, vision=vision.name,
                              prefix_sha256=digest(prefix), vision_sha256=digest(vision))
            args = SimpleNamespace(root=root, bc=bc, output=root/"run", workers=1, device="cpu", collector_device="cpu",
                batches=2, layouts_per_batch=3, group_size=3, seed_start=81, seed_span=41, seed=17,
                lr=.005, max_kl=1e-4, checkpoint_every=1, exclude_protocol=[], strength_mix="1,0,2")
            with (patch.object(outcome_train.sac, "excluded_layouts", return_value=(set(), set(), {})),
                  patch.object(outcome_train, "ProcessPoolExecutor", RecordedPool)):
                summary = json.loads(outcome_train.train(args).read_bytes())
            metrics = [json.loads(line) for line in (args.output/"metrics.jsonl").read_bytes().splitlines()]
            self.assertEqual(json.loads((args.output/"config.json").read_bytes())["strength_mix"], [1,0,2])
            self.assertTrue(all(m["layouts_by_strength"] == [1,0,2] for m in metrics))
            episodes = [json.loads(line) for line in (args.output/"episodes.jsonl").read_bytes().splitlines()]
            self.assertEqual(len(metrics), 2)
            self.assertEqual(len(episodes), summary["episodes"])
            self.assertEqual(summary["episodes"], 18)
            self.assertEqual(summary["optimizer_updates"], 1)
            self.assertTrue(summary["parameters_changed"])
            first, second = metrics
            self.assertEqual((first["mixed_groups"], second["mixed_groups"]), (2, 0))
            self.assertTrue(0 < first["step_fraction"] < 1)
            self.assertTrue(0 < first["post_update_kl"] <= args.max_kl)
            self.assertFalse(second["updated"])
            self.assertEqual(first["weights_sha256"], second["weights_sha256"])
            self.assertEqual(second["behavior_weights_sha256"], first["weights_sha256"])
            for group_start in range(0, len(episodes), args.group_size):
                group = episodes[group_start:group_start + args.group_size]
                outcomes = [r["success"] for r in group]
                self.assertEqual([r["leave_one_out_advantage"] for r in group],
                                 outcome_gradient.leave_one_out(outcomes).tolist())
            _, meta = policy.load_actor(bc)
            recovered, domain = evaluate.frozen_run(args.output, bc, meta, {"final", "middle"}, 1)
            self.assertEqual(domain, (81, 41))
            self.assertEqual(len(recovered), 2)
            self.assertTrue(all(r["stage"] == "outcome_rloo" and r["updates"] == 1 and
                                r["weights_sha256"] != actor_hash(actor) for r in recovered))

    def test_an_old_log_probability_mismatch_fails_even_when_all_episodes_tie(self):
        actor = policy.LocalActor()
        optimizer = torch.optim.Adam(actor.parameters(), lr=1.e-5)
        obs = torch.zeros(1, policy.HISTORY, policy.FRAME_SIZE)
        with torch.no_grad():
            _, xyz, vote, logp = outcome_gradient.draw_action(actor, obs)
        sample = dict(windows=obs.numpy(), latents=xyz.numpy(), votes=vote.numpy(), old_logp=(logp+1).numpy(),
                      row={"success":False})
        with self.assertRaises(AssertionError):
            outcome_train.update(actor, optimizer, [[sample, sample]], .02)

    def test_continuation_restores_verified_final_adam_and_supports_legacy_weight_only_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix, vision, bc = root/"prefix.pt", root/"vision.json", root/"bc.pt"
            prefix.write_bytes(b"prefix")
            vision.write_bytes(b"vision")
            (root/"protocol.json").write_text("{}")
            policy.save_actor(bc, policy.LocalActor(), stage="metric_stack_physical_bc", prefix=prefix.name,
                              vision=vision.name, prefix_sha256=digest(prefix), vision_sha256=digest(vision))
            args = SimpleNamespace(root=root,bc=bc,output=root/"one",workers=1,device="cpu",collector_device="cpu",
                batches=1,layouts_per_batch=3,group_size=3,seed_start=60,seed_span=6,seed=47,lr=.001,
                max_kl=.02,checkpoint_every=1,exclude_protocol=[],continue_from=None)
            with (patch.object(outcome_train.sac,"excluded_layouts",return_value=(set(),set(),{})),
                  patch.object(outcome_train,"ProcessPoolExecutor",RecordedPool)):
                first = json.loads(outcome_train.train(args).read_bytes())
                first_folder = args.output
                final = first["checkpoints"]["final"]
                state_path = first_folder/first["optimizer_state"]["file"]
                state = torch.load(state_path,weights_only=True)["optimizer"]
                self.assertTrue(state["state"])
                original = outcome_train.update
                def check_moments(actor, optimizer, *rest):
                    self.assertEqual(actor_hash(actor), final["weights_sha256"])
                    restored = optimizer.state_dict()
                    self.assertEqual(restored["param_groups"],state["param_groups"])
                    for key, values in state["state"].items():
                        for name, value in values.items():
                            torch.testing.assert_close(restored["state"][key][name],value,atol=0,rtol=0)
                    return original(actor,optimizer,*rest)
                args.continue_from, args.output, args.seed_start, args.lr = first_folder, root/"two", 90, None
                with patch.object(outcome_train,"update",side_effect=check_moments) as observed:
                    second = json.loads(outcome_train.train(args).read_bytes())
                self.assertEqual(observed.call_count,1)
                self.assertEqual(second["optimizer_initialization"],"restored_adam")
                self.assertEqual(second["checkpoints"]["initial"]["weights_sha256"],final["weights_sha256"])
                self.assertEqual(second["lifetime"]["optimizer_updates"],first["optimizer_updates"]+second["optimizer_updates"])
                self.assertEqual(policy.load_actor(args.output/"actor-final.pt")[1]["parent_sha256"],final["artifact_sha256"])
                meta = policy.load_actor(bc)[1]
                recovered, domains = evaluate.frozen_run(args.output,bc,meta,{"initial","final"},1,all_domains=True)
                self.assertEqual(domains,{(60,6),(90,6)})
                self.assertEqual(len(recovered),1)
                self.assertEqual(recovered[0]["updates"],second["lifetime"]["optimizer_updates"])

                args.continue_from, args.output, args.seed_start = args.output, root/"overlap", 60
                with self.assertRaisesRegex(ValueError,"overlaps"):
                    outcome_train.train(args)
                self.assertFalse(args.output.exists())

                args.continue_from, args.output, args.seed_start = first_folder,root/"legacy-next",120
                with state_path.open("ab") as stream:
                    stream.write(b"tampered")
                with self.assertRaisesRegex(ValueError,"Adam state differs"):
                    outcome_train.train(args)
                self.assertFalse(args.output.exists())

                config_path = first_folder/"config.json"
                cfg = json.loads(config_path.read_bytes())
                cfg.pop("optimizer_state_format")
                config_path.write_text(json.dumps(cfg))
                with self.assertRaisesRegex(ValueError,"summary"):
                    outcome_train.train(args)
                first["config_sha256"] = digest(config_path)
                first.pop("optimizer_state")
                first.pop("lifetime")
                (first_folder/"summary.json").write_text(json.dumps(first))
                state_path.unlink()
                def check_fresh(actor, optimizer, *rest):
                    self.assertEqual(actor_hash(actor),final["weights_sha256"])
                    self.assertEqual(optimizer.state_dict()["state"],{})
                    return original(actor,optimizer,*rest)
                with patch.object(outcome_train,"update",side_effect=check_fresh):
                    third = json.loads(outcome_train.train(args).read_bytes())
                self.assertEqual(third["optimizer_initialization"],"fresh_adam_from_legacy_final")
                self.assertEqual(third["continuation"]["final_actor_sha256"],final["artifact_sha256"])
                self.assertEqual(third["optimizer_state"]["sha256"],digest(args.output/"optimizer-final.pt"))


if __name__ == "__main__":
    unittest.main()
