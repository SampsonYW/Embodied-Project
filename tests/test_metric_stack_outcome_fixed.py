import json

import pytest
import torch

from embodied_project.strategies.metric_stack import outcome_fixed as fixed
from embodied_project.strategies.metric_stack import policy


def test_constant_world_bias_preserves_release_and_respects_motion_ball():
    action = torch.tensor([[0., .1, 0., .61], [.95, .3, 0., -.72]])
    assert fixed.biased_action(action, fixed.BIASES_MM["zero"]) is action
    biased = fixed.biased_action(action, fixed.BIASES_MM["plus_x"])
    torch.testing.assert_close((biased[0, :3] - action[0, :3])*policy.STEP_M*1000, torch.tensor([.35, 0., 0.]))
    torch.testing.assert_close(biased[:, 3], action[:, 3], rtol=0, atol=0)
    torch.testing.assert_close(torch.linalg.vector_norm(biased[1, :3]), torch.tensor(1.))
    assert biased[1, 0] / biased[1, 1] == pytest.approx((.95+.175)/.3)


def test_tuning_rule_and_balanced_layouts():
    scores = dict.fromkeys(fixed.BIASES_MM, 9)
    assert fixed.winner(scores) == "zero"
    scores["minus_x"] = scores["plus_y"] = 10
    assert fixed.winner(scores) == "minus_x"
    fixed.check_tuning_seeds(list(range(2, 20)))
    with pytest.raises(ValueError, match="six"):
        fixed.check_tuning_seeds(list(range(0, 54, 3)))


def test_frozen_eval_can_lose_to_zero_without_reselection(tmp_path, monkeypatch):
    bc = tmp_path / "bc.pt"
    policy.save_actor(bc, policy.LocalActor(), prefix="p.pt", prefix_sha256="p", vision="v.json", vision_sha256="v",
                      stage="metric_stack_physical_bc")
    monkeypatch.setattr(fixed, "excluded_layouts", lambda *_: (set(), set(), {}))
    seen = []

    def fake_layouts(output, seeds, setup, workers):
        names = setup[3]
        seen.append(names)
        rows = []
        for i, seed in enumerate(seeds):
            def success(name):
                return i > 0 and (name == "plus_x" if len(names) == 7 else name == "zero")
            branches = {k: dict(success=success(k), entered=i>0, audit={"matched": True}) for k in names}
            rows.append(dict(seed=seed, branches=branches))
        (output / "layouts.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
        return rows

    monkeypatch.setattr(fixed, "stream_layouts", fake_layouts)
    common = ["--root", str(tmp_path), "--bc", str(bc)]
    fixed.main([*common, "--output", "tune", "--first", "300", "--count", "18"])
    assert seen == [tuple(fixed.BIASES_MM)]
    source = tmp_path / "tune"
    chosen = json.loads((source / "selection.json").read_bytes())
    assert chosen["name"] == "plus_x" and chosen["tuning_successes"]["plus_x"] == 17
    with pytest.raises(ValueError, match="overlap"):
        fixed.main([*common, "--from-selection", "tune", "--output", "overlap", "--first", "301", "--count", "2"])
    fixed.main([*common, "--from-selection", "tune", "--output", "independent", "--first", "800", "--count", "3"])
    second = tmp_path / "independent"
    assert seen[-1] == ("zero", "plus_x")
    assert json.loads((second / "selection.json").read_bytes()) == chosen
    report = json.loads((second / "summary.json").read_bytes())
    assert report["selected"] == "plus_x" and report["groups"]["plus_x"]["lost_vs_bc"] == [801, 802]
    assert report["groups"]["plus_x"]["layouts"] == 3 and report["groups"]["plus_x"]["entered"] == 2
    (source / "layouts.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="has changed"):
        fixed.load_selection(source, chosen["bc_sha256"], [900])
