from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import release_assets
from embodied_project.strategies.metric_contact import outcome_gradient, policy as coarse, vision
from embodied_project.strategies.metric_stack import plugin, policy, prefix_outcome_rollouts as rollout
from embodied_project.strategies.metric_stack import prefix_outcome_train as trainer, sac
from embodied_project.strategies.neural_contact.local_policy import decode_action
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import write_json


def test_record_only_the_consumed_and_applied_prefix_draw():
    torch.set_num_threads(1)
    contact = SimpleNamespace(actor=coarse.LocalActor())
    audit = SimpleNamespace(before_draw=lambda w: None, observe=lambda state, info: None)
    recorder = rollout.PrefixDecisions(contact, audit, torch.Generator().manual_seed(241))
    d = SimpleNamespace(arm="right", phase=2, window=np.zeros((4, 48), np.float32), nominal=np.zeros(6, np.float32))
    raw = recorder.draw(d)
    joint = decode_action(d.nominal, raw)
    command = np.stack((joint, joint))
    contact.last_decision, contact.last_action = d, raw
    with pytest.raises(AssertionError, match="applied"):
        recorder.observe(None, dict(commanded_action=command, executed_target_joint_position=command+.01))
    assert not recorder.samples
    trace = rollout.PrefixDecisions(contact, audit, torch.Generator().manual_seed(241))
    np.testing.assert_array_equal(trace.draw(d), raw)
    trace.observe(None, dict(commanded_action=command, executed_target_joint_position=command))
    trace.observe(None, {})
    sample = trace.record(dict(seed=2, steps=2, success=False, partial=False, decisions=0,
                               last_decision_step=None, final_transition_steps=None, final_transition_reward=None,
                               final_bootstrap=None, course_reward_credit_to_last_action=None, shaped_return=0.))
    assert sample["row"]["precision_decisions"] == 0 and sample["row"]["decisions"] == 1
    assert sample["row"]["final_transition_steps"] == 2 and sample["row"]["final_transition_reward"] == 0
    old = outcome_gradient.log_probability(contact.actor, torch.from_numpy(sample["windows"]),
                                           torch.from_numpy(sample["latents"])).detach().numpy()
    np.testing.assert_allclose(old, sample["old_logp"], atol=1e-5)


class RecordedPool:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    @torch.no_grad()
    def map(self, fn, jobs):
        for version, weights, seed, streams in jobs:
            actor = coarse.LocalActor().eval()
            actor.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
            records = []
            for i, stream in enumerate(streams):
                n = 0 if seed % 3 == 0 else 3
                x = torch.full((n, 4, 48), .1)
                if n:
                    _, latent, old = outcome_gradient.draw_action(actor, x, torch.Generator().manual_seed(stream))
                else:
                    latent, old = torch.empty(0, 6), torch.empty(0)
                won = bool(n and i < 2)
                row = dict(seed=seed, actor_version=version, action_seed=stream, partial=False, steps=17,
                           success=won, decisions=n, prefix_decisions_by_phase={1:n}, precision_decisions=int(won),
                           lift_handoff={"two_finger_held":won}, placement_handoff={"verified_loaded":True} if won else None,
                           final_supported=won, final_xy_m=.003, camera_condition="normal" if seed%3==0 else "strong")
                records.append(dict(windows=x.numpy(), latents=latent.numpy(), old_logp=old.numpy(), row=row))
            yield records


def test_native_mix_updates_prefix_only_and_freezes_portable_complete_policy(tmp_path, monkeypatch):
    full = tmp_path / "outputs/stack/placement"
    contact = tmp_path / "outputs/stack/contact"
    assets = tmp_path / "configs/policies"
    assets.mkdir(parents=True)
    planner = assets / "stack.json"
    write_json(planner, {"task":"stack"})
    (assets / "sensor.bin").write_bytes(b"test")
    sensor = assets / "sensor.json"
    write_json(sensor, {"checkpoint":{"relative_to":"bundle", "path":"sensor.bin", "sha256":digest(assets/"sensor.bin")}})
    def fake_sensor(root, path, device):
        return SimpleNamespace(task="stack", bundle_sha256=digest(path), split_seeds={"training":[34], "validation":[36]})
    monkeypatch.setattr(vision, "MetricSensor", fake_sensor)
    monkeypatch.setattr(release_assets, "MetricSensor", fake_sensor)
    coarse_sources = dict(task="stack", vision=sensor.relative_to(tmp_path).as_posix(), vision_sha256=digest(sensor),
                          planner_sha256=digest(planner), camera_stride=2)
    base_prefix = coarse.LocalActor()
    prefix_path = coarse.save_actor(contact/"bc.pt", base_prefix, stage="metric_physical_bc", **coarse_sources)
    write_json(contact/"protocol.json", dict(coarse_sources, action_contract=coarse.FORMAT,
                                            training_seeds=[1], validation_seeds=[2]))
    fine_sources = dict(prefix=prefix_path.relative_to(tmp_path).as_posix(), prefix_sha256=digest(prefix_path),
                        alignment=None, alignment_sha256=None, vision=coarse_sources["vision"], vision_sha256=digest(sensor))
    fixed = policy.LocalActor()
    with torch.no_grad():
        fixed.mean.bias[3] = .4
    bc = policy.save_actor(full/"bc.pt", fixed, stage="metric_stack_physical_bc", **fine_sources)
    write_json(full/"protocol.json", dict(fine_sources, training_seeds=[5], validation_seeds=[8]))
    monkeypatch.setattr(trainer, "ProcessPoolExecutor", RecordedPool)
    args = SimpleNamespace(root=tmp_path, bc=bc, output=Path("outputs/train"), workers=2, batches=1,
                           seed=91, seed_start=300, seed_span=450, device="cpu", collector_device="cpu", lr=5e-5,
                           max_kl=.01, checkpoint_every=1, exclude_protocol=[])
    result = sac.read(trainer.train(args))
    out = tmp_path / args.output
    report = sac.read(out/"metrics.jsonl")
    assert report["mixed_groups"] == 4 and report["layouts_by_strength"] == [2,0,4] and report["optimizer_updates"] == 1
    assert report["physical"]["no_placement_with_prefix_decisions"] == 8
    assert report["by_camera_condition"]["normal"]["episodes"] == 8
    assert result["lifetime"]["episodes"] == 24 and result["parameters_changed"]
    rec = result["checkpoints"]["final"]
    assert rec["prefix_weights_sha256"] != actor_hash(base_prefix)
    assert rec["precision_weights_sha256"] == actor_hash(fixed) == rec["weights_sha256"]
    candidate = out / rec["file"]
    captured, meta = policy.load_actor(candidate)
    assert type(captured) is policy.LocalActor and meta["stage"] == trainer.STAGE
    assert meta["parent_sha256"] == digest(bc) and meta["prefix_sha256"] == digest(out/rec["prefix_file"])
    cp, cmeta = coarse.load_actor(out / rec["prefix_file"])
    assert cmeta["parent_sha256"] == digest(prefix_path) and actor_hash(cp) == rec["prefix_weights_sha256"]
    runtime = tmp_path / "frozen"
    item = release_assets.freeze_candidate(tmp_path, runtime, "stack", "prefix", {
        "actor":candidate.relative_to(tmp_path).as_posix(), "sha256":rec["artifact_sha256"]}, set())
    assert item["prefix_identity"][0] == rec["prefix_artifact_sha256"]
    options = plugin.configure("stack", dict(artifact=item["actor"], sha256=item["sha256"]), runtime)
    assert options["prefix_sha256"] == rec["prefix_artifact_sha256"]
