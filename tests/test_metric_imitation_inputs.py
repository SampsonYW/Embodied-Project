import importlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import embodied_project.training.imitation.__main__ as bc_workflow
import embodied_project.training.reinforcement.layouts as evaluate
import embodied_project.policy.contact.policy as policy
import embodied_project.perception.wrist.sensor as vision
from embodied_project.controllers.grasp_retry.evidence import SeparatedEvidence
import embodied_project.training.imitation.collect_placement as collect
import embodied_project.policy.stack.policy as placement


@pytest.mark.parametrize("task,arm", [("lift", "right"), ("sort", "left"), ("sort", "right"), ("stack", "right")])
def test_offline_and_online_share_selected_xy_but_keep_wrist_when_hidden(task, arm):
    sensor = vision.MetricSensor.__new__(vision.MetricSensor)
    sensor.task, sensor.arms = task, tuple(vision.ARM_COLORS[task])
    colors = vision.ARM_COLORS[task][arm]
    frames = np.zeros((2, 4, 5, 3), np.uint8)
    frames[1] = 1
    q = np.zeros((2, 6), np.float32)

    def predictions(images, colors):
        visible = images[:, 0, 0, 0] == 1
        return {c: (np.tile([.20, -.13], (len(images), 1)), visible.astype(float), visible) for c in colors}

    sensor.selected_front = SimpleNamespace(predict_batch=predictions, calibrated=None)
    sensor.encode_views = lambda images: len(images)
    sensor.wrist_encoded = lambda n, q, arm: {c: (torch.full((n, 3), .01), torch.full((n,), .9)) for c in colors}
    batch = sensor.measure_batch(frames, frames, q, arm)
    for i in range(len(q)):
        online = sensor.measure(frames[i], frames[i], q[i], arm)
        offline = {c: (xy[i], rel[i], p[i]) for c, (xy, rel, p) in batch.items()}
        encode = lambda obj: policy.frame(obj, q[i], None, None, q[i], task, arm, 1, 0)
        vector = encode(online)
        np.testing.assert_array_equal(vector, encode(offline))
        planner = sensor.estimate_xy(frames[i], colors)
        for c in colors:
            np.testing.assert_equal(planner[c], online[c][0])
            color_index = policy.COLORS.index(c)
            start = color_index * 6
            assert vector[12 + color_index] == i
            np.testing.assert_allclose(vector[start:start+2], np.array([.20, -.13]) * i / .25)
            np.testing.assert_allclose(vector[start+2:start+6], [.09, .09, .09, .9], atol=1e-7)


def test_occlusion_does_not_mean_a_missed_grasp_or_perfect_stack_alignment():
    gate = SeparatedEvidence()
    gate.votes = gate.separation_votes = 1
    positive, row = gate.update(2, dict(pad=np.zeros(3), cube=np.zeros(3), front=np.full(2, np.nan), visibility=1.))
    assert not positive and row["reason"] == "front_withheld" and gate.votes == gate.separation_votes == 0
    q = np.zeros(6)
    coords = np.array([.20, -.13])
    metrics = dict(red=(coords.copy(), np.zeros(3), .9), green=(coords.copy(), np.zeros(3), .9))
    sense = SimpleNamespace(metrics=metrics, delta_xy_m=np.zeros(2), gap_m=.002, ready_prob=.5,
                            red_visible_prob=.9, green_visible_prob=.9, attachment_valid=False, attachment_age=-1)
    def encoded():
        return placement.frame(sense, q, q, None, q, q, None, 0, 0)[0]
    np.testing.assert_equal(encoded()[11:13], [0, 0])
    metrics["red"][0][:] = np.nan
    assert np.isfinite(encoded()).all() and np.all(encoded()[11:13] > 6)


def test_all_steps_parse_on_their_own_cli_without_starting_any_work(tmp_path, monkeypatch, capsys):
    out = tmp_path/"future"
    argv = ["--output", str(out), "--device", "cpu"]
    bc_workflow.main([*argv, "--plan"])
    plan = json.loads(capsys.readouterr().out)
    assert [p["parameters"]["task"] for p in plan[:3]] == ["lift", "stack", "sort"]
    assert plan[3]["parameters"]["prefix"] == str(out/"stack/contact/bc.pt")
    assert plan[4]["parameters"]["features"] == str(out/"stack/placement-demos/precision_features.npz")
    assert not out.exists()

    calls = []
    def parse_only(command, **kwargs):
        module = importlib.import_module(command[2])
        monkeypatch.setattr(module, "run", lambda args: calls.append(args))
        monkeypatch.setattr(sys, "argv", [command[2], *command[3:]])
        module.main()
    # The production recipe pins this separately distributed observer before dispatch.
    monkeypatch.setattr(bc_workflow, "digest", lambda _: "58fa2ddbab3cd93d84e622707b2d670ad21c5ab9b313e3895b4fdc7abfa6d390")
    monkeypatch.setattr(bc_workflow.subprocess, "run", parse_only)
    bc_workflow.main(argv)
    assert len(calls) == 5 and not out.exists()
    domains = set()
    for args in calls[:4]:
        for start, count in ((args.train_seed, args.train_layouts), (args.validation_seed, args.validation_layouts)):
            ids = set(range(start, start+count))
            assert not (domains & ids) and {s % 3 for s in ids} == {0, 1, 2}
            domains.update(ids)


def test_first_pick_and_empty_transport_use_independent_denominators():
    base = dict(success=False, planner_rejection=None, decisions=8, final_stable=True, final_robot_contact=False,
                final_red_in_target=False, final_green_in_target=False)
    old = {"lift": {"two_finger_held": False}}
    new = {"lift": {"two_finger_held": True}, "transport_entry": {"fingers": 2}}
    rows = [dict(base, stage_events={"right": new}, superseded_grasps=[dict(arm="right", stage_events=old)]),
            dict(base, stage_events={"right": {**old, "transport_entry": {"fingers": 0}}}),
            dict(base, stage_events={"right": {"lift": {"two_finger_held": True}}})]
    counts = evaluate.episode_counts(rows, "sort")["arms"]
    assert counts["right"]["first_verified_lift_rate_per_layout"] == pytest.approx(1/3)
    assert counts["right"]["verified_lift"] == 2 and counts["right"]["empty_transport_rate"] == .5
    assert counts["left"]["empty_transport_rate"] is None


@pytest.mark.parametrize("stage,sensor_hash", [("sac", "expected"), ("metric_physical_bc", "old")])
def test_placement_continuation_rejects_incompatible_prefix_before_collection(tmp_path, monkeypatch, stage, sensor_hash):
    args = SimpleNamespace(root=tmp_path, prefix="prefix.pt", output="out", alignment=None, bc_vision="vision.json",
                           train_layouts=3, validation_layouts=3, workers=1, training_controls=0, noise=.003)
    monkeypatch.setattr(collect.policy, "sources", lambda *_: {})
    monkeypatch.setattr(collect.policy, "source_path", lambda *_: tmp_path/"prefix.pt")
    monkeypatch.setattr(collect, "digest", lambda _: "expected")
    monkeypatch.setattr(collect.coarse, "load_actor", lambda *a, **kw: (None, dict(stage=stage, vision_sha256=sensor_hash)))
    with pytest.raises(ValueError, match="requires the contact BC"):
        collect.run(args)
    assert not (tmp_path/"out/scenes").exists()
