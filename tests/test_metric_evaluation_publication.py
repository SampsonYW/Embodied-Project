import json

import numpy as np
import pytest

from embodied_project.evaluation import publication
from embodied_project.experiments.manifest import create_manifest
from embodied_project.strategies.control.simulation import sample_case
from embodied_project.strategies.metric_contact.audit_report import AuditRecording, strong_report
from embodied_project.workbench.server import create_app


def test_course_report_is_discoverable_during_execution_and_archived(tmp_path, monkeypatch):
    client = create_app(tmp_path).test_client()
    archive = tmp_path / "outputs/experiment/course-bc"
    job = dict(task="lift", controller="metric_contact", cases=[], seeds=[2], grid=[1, 1])

    def simulate(config, *, output_dir, title, workers, root):
        output_dir.mkdir(parents=True)
        create_manifest(output_dir, "evaluation", config, title=title, planned=1)
        key = json.loads((archive / "workbench.json").read_bytes())["run_id"]
        listing = client.get("/api/runs?scope=reports").json
        assert [(r['id'], r['title']) for r in listing] == [(key, title)]
        assert client.get("/api/runs/" + key).json["summary"]["pending"] == 1
        (output_dir / "trajectories").mkdir()
        (output_dir / "trajectories/fixture.npz").write_bytes(b"recorded")

    monkeypatch.setattr(publication, "run_suite", simulate)
    result = publication.run_course_report({"jobs": [job]}, archive=archive, title="Lift audit", root=tmp_path)
    assert (result / "trajectories/fixture.npz").read_bytes() == b"recorded"
    with pytest.raises(FileExistsError):
        publication.run_course_report({"jobs": [job]}, archive=archive, title="Another", root=tmp_path)
    assert len(client.get("/api/runs?scope=reports").json) == 1


def test_independent_audit_streams_only_selected_complete_episodes(tmp_path):
    client = create_app(tmp_path).test_client()
    picked = dict(path="selected.pt", sha256="file", weights_sha256="actor")
    seeds = [2, 5]
    with strong_report(tmp_path, tmp_path, "stack", "metric_stack", picked, seeds, .003, "cpu", 1) as (append, flag):
        key = json.loads((tmp_path / "strong-workbench.json").read_bytes())["run_id"]
        assert not flag.exists()
        for i, seed in enumerate(seeds):
            case = sample_case("stack", np.random.default_rng(seed), 1)
            row = dict(seed=seed, strength=1, steps=171, partial=False, stochastic=False,
                       success=i == 0, course_timeout=i == 1, condition_sha256="conditions",
                       actuator_seed=case.actuator_seed, weights_sha256="actor")
            append(dict(row, weights_sha256="other"))
            append(row)
            live = client.get("/api/runs/" + key).json
            assert live["state"] == "running"
            assert live["summary"]["completed"] == i + 1
        assert not live["rerunnable"]
    final = client.get("/api/runs/" + key).json
    assert final["state"] == "completed"
    assert final["summary"]["by_case"][0]["successes"] == 1
    assert [r["termination_reason"] for r in final["episodes"]] == ["success", "time_limit"]
    assert not any(r["trajectory_id"] for r in final["episodes"])


def test_incomplete_audit_never_publishes_a_completed_score(tmp_path):
    actor = dict(path="selected.pt", sha256="file", weights_sha256="actor")
    with pytest.raises(ValueError, match="Incomplete selected audit"):
        with strong_report(tmp_path, tmp_path, "lift", "metric_contact", actor, [2], .003, "cpu", 1):
            pass
    key = json.loads((tmp_path / "strong-workbench.json").read_bytes())["run_id"]
    detail = create_app(tmp_path).test_client().get("/api/runs/" + key).json
    assert detail["state"] == "error"
    assert detail["summary"]["pending"] == 1


def test_required_replay_must_exist_before_episode_is_listed(tmp_path):
    case = sample_case("lift", np.random.default_rng(2), 1)
    actor = dict(path="selected.pt", sha256="file", weights_sha256="actor")
    row = dict(seed=2, strength=1, steps=80, partial=False, stochastic=False, success=True,
               condition={"sha256": "condition", "actuator_seed": case.actuator_seed}, weights_sha256="actor")
    with pytest.raises(ValueError, match="trajectory has not been published"):
        with strong_report(tmp_path, tmp_path, "lift", "metric_contact", actor, [2], .003, "cpu", 1,
                           recording_required=True) as (append, flag):
            append(row)
    assert (flag.parent / "episodes.jsonl").read_bytes() == b""


def test_recording_observes_reset_and_real_executed_targets(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from embodied_project.sim import recording
    from embodied_project.strategies.control.simulation import PhysicsEpisode

    frames = []

    class Writer:
        def __init__(self, directory, mode):
            assert directory == tmp_path and mode == "trajectory"
            self.times = frames

        def __call__(self, ep, env, step, obs, info):
            frames.append((step, obs, info))

        def finalize(self, episode_id):
            self.trace = "trajectories/" + episode_id + ".npz"

    monkeypatch.setattr(recording, "SimulationRecorder", Writer)
    physics = PhysicsEpisode.__new__(PhysicsEpisode)
    physics.env = SimpleNamespace(step=lambda applied:("after", 1, True, False,
        {"task_metrics": {"success": True}, "elapsed_steps": 1, "executed_target_joint_position": applied}))
    physics.actuate = lambda command: command + .1
    case = sample_case("lift", np.random.default_rng(2), 1)
    finish = AuditRecording(tmp_path, "metric_contact", "actor").begin("lift", case, physics, "reset")
    assert physics.step(1)[-1] == {"success": True}
    assert finish(1).endswith(f"s{case.layout_seed}.npz")
    assert [(f[0], f[1]) for f in frames] == [(0, "reset"), (1, "after")]
    assert frames[-1][2]["commanded_action"] == 1 and frames[-1][2]["executed_target_joint_position"] == 1.1
