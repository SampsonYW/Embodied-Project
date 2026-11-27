import json

import pytest

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact import __main__ as entry, local_policy
from embodied_project.strategies.neural_contact.evaluate import readiness


@pytest.mark.parametrize("status, expected", [("failure", False), ("success", True)])
def test_only_a_completed_task_opens_the_rl_stage(tmp_path, status, expected):
    row = dict(case="baseline", status=status, metrics={"max_two_finger_lift_streak": 4})
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    result = readiness(tmp_path)
    assert result["ready"] is expected
    assert result["cases"]["baseline"]["verified_grasps"] == 1
    assert result["successes"] == int(expected)


def test_online_recognizes_supervised_local_artifact_and_stops_on_missed_grasp(tmp_path, monkeypatch):
    sensor = tmp_path / "sensor"
    sensor.write_bytes(b"test sensor")
    bc = local_policy.save_actor(tmp_path / "bc.pt", local_policy.LocalActor(), task="lift",
                                 vision=sensor.name, vision_sha256=digest(sensor), stage="local_physical_bc")
    recipe = dict(task="lift", vision=sensor.name, camera_stride=2, training_budget_seconds=10,
                  optimization_seeds=[419], training=dict(seed_start=50, seed_span=100),
                  development=dict(first=200, count=1), evaluation=dict(first=300, count=1, cases=[]))
    def missed(root, options, model, out, split, device):
        assert model == bc and split == "development"
        out.mkdir()
        row = {"case":"baseline", "status":"failure", "metrics":{}}
        (out / "episodes.jsonl").write_text(json.dumps(row), encoding="utf-8")
        return out
    monkeypatch.setattr(entry, "evaluate", missed)
    out = tmp_path / "run"
    assert entry.online(tmp_path, recipe, bc, out, 1, "cpu") is False
    assert not (out / "seed-419").exists()
    assert entry.assess(tmp_path, out, "cpu") == {}
