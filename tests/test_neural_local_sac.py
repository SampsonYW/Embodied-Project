import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact import local_policy, model, sac
from embodied_project.strategies.neural_contact.sampler import Decisions, LiftEvents, controller_contract, no_following_decision


def lift_metrics(height, streak, success=False):
    return dict(cube_bottom_height_m=height, required_clearance_m=.05, success_streak=streak, success=success)


def test_lift_reports_actual_contacts_when_course_finishes_before_the_script():
    event = LiftEvents()
    for t in range(3):
        event.observe(t+1, ("right",2,t,3), lift_metrics(.01,0), 2, False, False)
    assert event.close["two_finger_contact_streak"] == 3
    assert not event.close["two_finger_held"]
    for t in range(5):
        event.observe(t+4, ("right",3,t,26), lift_metrics(.053,t+1,t==4), 2, t==4, False)
    assert event.handoff["observed_at"] == "early_course_success"
    assert event.handoff["two_finger_held"] and event.end["step"] == 8
    assert event.end["phase_tick"] == 4 and event.end["course_clear_streak"] == 5

    thrown = LiftEvents()
    for t in range(5):
        thrown.observe(t+1, ("right",2,t,20), lift_metrics(.06,t+1,t==4), 0, t==4, False)
    assert thrown.end["course_success"] and not thrown.handoff["held"]
    assert thrown.close is None and thrown.handoff["phase"] == 2


def test_lift_keeps_scheduled_handoff_and_assigns_scripted_success_to_final_jaw_action():
    event = LiftEvents()
    event.observe(50, ("right",3,25,26), lift_metrics(.052,1), 1, False, False)
    event.observe(54, None, lift_metrics(.054,5,True), 0, True, False)
    assert event.handoff["observed_at"] == "scheduled_lift_end" and event.handoff["step"] == 50
    assert event.end["step"] == 54 and event.end["course_success"]
    planner = SimpleNamespace(finished=False, motion_phase=("right",3,6,26))
    assert no_following_decision(planner, "lift", residual=True)
    assert not no_following_decision(planner, "lift", residual=False)
    assert not no_following_decision(planner, "stack", residual=True)
    buf = Decisions(.9)
    buf.start(np.zeros((4,48)), np.ones(6))
    for reward in (0., 0., 0., 1.):
        buf.step(reward)
    buf.close(None, bootstrap=False)
    assert len(buf.rows) == 1 and buf.rows[0][2] == pytest.approx(.9**3) and buf.rows[0][4:] == (0.,4)


def test_same_shape_demonstrations_must_match_residual_action_semantics(tmp_path):
    archive = tmp_path/"labels.npz"
    arr = dict(train_obs=np.zeros((3,4,48),np.float32), train_actions=np.zeros((3,6),np.float32))
    meta = dict(format=local_policy.FORMAT, task="lift", camera_stride=2, vision_sha256="v", planner_sha256="p")
    np.savez(archive, **arr)
    with pytest.raises(ValueError, match="actual nominal"):
        sac.training_demos(archive, "cpu", policy_meta=meta)
    assert sac.training_demos(archive, "cpu")[0].shape == (3,4,48)
    labels = dict(meta, action_contract=local_policy.FORMAT, action_limits_rad=local_policy.LOCAL_LIMITS.tolist())
    np.savez(archive, **arr, metadata=json.dumps(labels), action_contract=local_policy.FORMAT)
    assert sac.training_demos(archive, "cpu", policy_meta=meta)[1].shape == (3,6)
    with pytest.raises(ValueError, match="contracts differ"):
        sac.training_demos(archive, "cpu", policy_meta=dict(meta, format=model.FORMAT))
    with pytest.raises(ValueError, match="sources or output limits"):
        sac.training_demos(archive, "cpu", policy_meta=dict(meta, planner_sha256="changed"))


def test_public_sac_entry_keeps_residual_format_and_updates_the_gru(tmp_path, monkeypatch):
    assert controller_contract(local_policy.FORMAT)[2] is local_policy.LocalActor
    assert controller_contract(model.FORMAT)[2] is model.ContactActor
    folder = tmp_path/"configs"/"policies"
    folder.mkdir(parents=True)
    planner = folder/"lift.json"
    planner.write_text("{}", encoding="utf8")
    vision = tmp_path/"sensor.bin"
    vision.write_bytes(b"same RGB detector")
    start = tmp_path/"bc.pt"
    local_policy.save_actor(start, local_policy.LocalActor(), task="lift", vision=vision.name,
        vision_sha256=digest(vision), planner_sha256=digest(planner), stage="bc", camera_stride=2)
    initial, _ = local_policy.load_actor(start)
    stop = tmp_path/"stop.request"

    class FixedEpisodes:
        def __init__(self, workers, root, meta, *args):
            assert meta["format"] == local_policy.FORMAT
            self.round = 0

        def collect(self, *jobs):
            self.round += 1
            if self.round == 2:
                stop.touch()
                return [([], dict(seed=0,steps=0,decisions=0,partial=True))]
            rng = np.random.default_rng(31)
            rows = [(rng.normal(size=(4,48)), rng.uniform(-.5,.5,6), .3, rng.normal(size=(4,48)), .99, 1)
                    for _ in range(12)]
            return [(rows, dict(seed=jobs[0][2],steps=40,decisions=12,partial=False,success=True))]

        def close(self):
            pass

    monkeypatch.setattr(sac,"Collectors",FixedEpisodes)
    out = tmp_path/"rl"
    summary = sac.train(tmp_path,start,out,seconds=120,workers=1,device="cpu",batch_size=4,warmup=4,
                        updates_per_decision=.25,replay_capacity=32,stop_file=stop)
    report = json.loads(summary.read_bytes())
    assert report["optimizer_updates"] == 3 and report["action_contract"] == local_policy.FORMAT
    retained, meta = local_policy.load_actor(out/"actor-final.pt")
    assert meta["stage"] == "sac" and meta["parent_sha256"] == digest(start)
    assert not torch.equal(retained.memory.weight_ih_l0, initial.memory.weight_ih_l0)
