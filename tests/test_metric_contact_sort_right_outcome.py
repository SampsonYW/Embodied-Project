from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import release_assets
from embodied_project.strategies.metric_contact import outcome_gradient, plugin, policy, sort_right_outcome_train as train
from embodied_project.strategies.metric_contact import sort_right_policy as routed, sort_right_rollouts as rollout, vision
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import write_json


def test_mixed_observation_batch_and_frozen_left_execution():
    torch.set_num_threads(1)
    right, left = policy.LocalActor(), policy.LocalActor()
    with torch.no_grad():
        right.mean.bias.fill_(.3)
        left.mean.bias.fill_(-.7)
    actor = routed.SortRightActor(right, left)
    x = torch.zeros(4, 4, 48)
    x[:, :-1, 42] = 1
    x[:, -1, 42] = torch.tensor([1.,0.,1.,0.])
    mask = x[:, -1, 42] == 1
    torch.testing.assert_close(actor(x)[mask], left(x[mask]))
    torch.testing.assert_close(actor(x)[~mask], right(x[~mask]))
    for _ in range(3):
        action, logp = actor.sample(x)
        torch.testing.assert_close(action[mask], left(x[mask]), rtol=0, atol=0)
        assert (logp[mask] == 0).all()
    x[2,-1,42] = .4
    with pytest.raises(ValueError, match="left-arm feature"):
        actor(x)


def test_collector_filters_left_scores_and_checks_actual_issued_target():
    torch.set_num_threads(1)
    right, left = policy.LocalActor(), policy.LocalActor()
    active = SimpleNamespace()
    trace = rollout.ArmDecisions(active, left, SimpleNamespace(before_draw=lambda w:None, observe=lambda s,i:None),
                                 torch.Generator().manual_seed(7))
    actions = []
    for arm in ("right", "left", "left"):
        w = torch.zeros(1,4,48)
        w[0,-1,42] = float(arm == "left")
        with torch.no_grad():
            act = trace.draw(right, w)[0].numpy()
        expected = policy.decode_action(np.zeros(6), act)
        active.last_decision = SimpleNamespace(arm=arm, window=w[0].numpy(), nominal=np.zeros(6))
        active.last_action = act
        issued = np.zeros((2,6))
        issued[ARM_INDEX[arm]] = expected
        trace.observe(None, dict(commanded_action=issued, executed_target_joint_position=issued))
        actions.append((None,None,0.,None,1.))
    actions[-1] = (None,None,1.,None,0.)
    row = dict(steps=3, seed=5, partial=False, censored=False, stochastic=True, success=True, shaped_return=1.,
               final_red_in_target=True, final_green_in_target=True, final_stable=True, final_robot_contact=False,
               decisions=3, decisions_by_arm_skill={"right:pick":1,"left:pick":2})
    recorded = trace.record(actions, row)
    assert recorded["windows"].shape == (1,4,48) and recorded["latents"].shape == (1,6)
    assert len(recorded["old_logp"]) == 1 and row["decisions"] == 1 and row["frozen_left_decisions"] == 2
    assert row["right_decision_to_end_steps"] == 3 and row["reward_for_right_trajectory"] == 1.
    with torch.no_grad():
        act = trace.draw(right, w)[0].numpy()
    active.last_action = act
    with pytest.raises(AssertionError, match="left"):
        trace.observe(None, dict(commanded_action=issued, executed_target_joint_position=issued + .01))


class Traces:
    def __init__(self,*args,**kwargs):
        pass
    def __enter__(self):
        return self
    def __exit__(self,*args):
        pass

    @torch.no_grad()
    def map(self, fn, jobs):
        for version, weights, seed, streams in jobs:
            actor = policy.LocalActor()
            actor.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
            rows = []
            for i, stream in enumerate(streams):
                n = 0 if seed%3==0 else 3
                w = torch.zeros(n,4,48)
                if n:
                    _, latent, score = outcome_gradient.draw_action(actor, w, torch.Generator().manual_seed(stream))
                else:
                    latent, score = torch.empty(0,6), torch.empty(0)
                won = bool(n and i<2)
                row = dict(seed=seed, actor_version=version, action_seed=stream, right_decisions=n, frozen_left_decisions=5,
                           decisions=n, controller_decisions=n+5, steps=15, partial=False, success=won, stage_events={},
                           final_red_in_target=won, final_green_in_target=True, final_stable=True, final_robot_contact=False,
                           planner_rejection=None, camera_condition="strong" if seed%3==2 else "normal")
                rows.append(dict(windows=w.numpy(), latents=latent.numpy(), old_logp=score.numpy(), row=row))
            yield rows


def test_trainer_publishes_authenticated_complete_routing_without_changing_left(tmp_path, monkeypatch):
    import json
    torch.set_num_threads(1)
    src = tmp_path/"configs/policies"
    src.mkdir(parents=True)
    write_json(src/"sort.json", {"task":"sort"})
    (src/"sensor.bin").write_bytes(b"vision")
    write_json(src/"sensor.json", {"checkpoint":{"relative_to":"bundle", "path":"sensor.bin", "sha256":digest(src/"sensor.bin")}})
    def fake_sensor(root, path, device):
        return SimpleNamespace(task="sort", bundle_sha256=digest(path), split_seeds={"training":[21],"validation":[22]})
    monkeypatch.setattr(vision, "MetricSensor", fake_sensor)
    monkeypatch.setattr(release_assets, "MetricSensor", fake_sensor)
    monkeypatch.setattr(train, "ProcessPoolExecutor", Traces)
    sources = dict(task="sort", vision="configs/policies/sensor.json", vision_sha256=digest(src/"sensor.json"),
                   planner_sha256=digest(src/"sort.json"), camera_stride=2)
    base = policy.LocalActor()
    bc = policy.save_actor(tmp_path/"outputs/base/bc.pt", base, stage="metric_physical_bc", **sources)
    write_json(bc.parent/"protocol.json", dict(sources, action_contract=policy.FORMAT, training_seeds=[3],validation_seeds=[5]))
    args = SimpleNamespace(root=tmp_path, bc=bc, output=Path("outputs/right"), workers=2, batches=1, lr=5e-5,
                           max_kl=.01, seed=73, seed_start=300, seed_span=600, device="cpu", collector_device="cpu",
                           checkpoint_every=1, exclude_protocol=[])
    summary = json.loads(train.train(args).read_bytes())
    out = tmp_path/args.output
    metrics = json.loads((out/"metrics.jsonl").read_bytes())
    assert metrics["mixed_groups"] == 4 and metrics["layouts_by_strength"] == [2,0,4] and metrics["episodes"] == 24
    assert (metrics["decisions"], metrics["physical"]["frozen_left_decisions"],metrics["physical"]["no_right_decisions"]) == (48,120,8)
    rec = summary["checkpoints"]["final"]
    assert summary["parameters_changed"] and rec["left_weights_sha256"] == actor_hash(base) != rec["right_weights_sha256"]
    path = out/rec["file"]
    merged, meta = policy.load_actor(path)
    assert meta["parent_sha256"] == digest(bc) and actor_hash(merged) == rec["weights_sha256"]
    item = release_assets.freeze_candidate(tmp_path, tmp_path/"frozen", "sort", "right", {
        "actor":path.relative_to(tmp_path).as_posix(), "sha256":rec["artifact_sha256"]}, set())
    assert item["weights_sha256"] == rec["weights_sha256"]
    options = plugin.configure("sort", dict(artifact=item["actor"], sha256=item["sha256"]), tmp_path/"frozen")
    assert options["sha256"] == item["sha256"]
    original, _ = policy.load_actor(bc)
    assert type(original) is policy.LocalActor
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["actor"]["left.mean.bias"][0] += 1.
    torch.save(payload, out/"mutated.pt")
    with pytest.raises(ValueError, match="arm weights"):
        policy.load_actor(out/"mutated.pt")
