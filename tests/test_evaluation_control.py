import json
from pathlib import Path

import numpy as np
import pytest

from embodied_project.evaluation.control import request_stop

yaml = pytest.importorskip("yaml")
from embodied_project.evaluation import runner


def _recipe(tmp_path):
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump({"jobs": [{"task": "lift", "controller": "hold", "max_steps": 3,
                    "seeds": [0, 1, 2], "cases": [{"name": "baseline"}, {"name": "side"}]}]}))
    return path


class TestEnvironment:
    __test__ = False

    def __init__(self):
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def reset(self, seed, options):
        self.steps = 0
        return {"joint_position": np.zeros((2, 6), dtype=np.float32)}, {"task_metrics": {"success": False}}

    def step(self, action):
        self.steps += 1
        success = self.steps == 3
        return {"joint_position": np.zeros((2, 6), dtype=np.float32)}, float(success), success, False, {"task_metrics": {"success": success}}


class FrameLog:
    def __init__(self, output):
        self.output = output

    def __call__(self, ep, env, step, obs, info):
        with (self.output / ep["episode_id"]).open("a") as stream:
            print(step, file=stream)

    def finalize(self, episode_id):
        path = self.output / episode_id
        return {"path": episode_id, "frames": len(path.read_text().splitlines())} if path.exists() else None


def test_cooperative_stop_preserves_prior_results_and_partial_recording(tmp_path, monkeypatch):
    envs = []

    def make(*args, **kwargs):
        envs.append(TestEnvironment())
        return envs[-1]

    monkeypatch.setattr(runner, "make_environment", make)
    out = tmp_path / "run"
    assert not request_stop(out)
    frames = []

    class ControlledWriter(FrameLog):
        def __call__(self, ep, env, step, obs, info):
            super().__call__(ep, env, step, obs, info)
            frames.append((ep["seed"], step, info["episode_end"]))
            if ep["seed"] == 1 and step == 0:
                assert json.loads((out / "run-state.json").read_text())["completed"] == 1
                assert request_stop(out) and request_stop(out)

    runner.run_suite(_recipe(tmp_path), output_dir=out, writer_factory=ControlledWriter)
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["success", "interrupted"]
    assert [r["replay"]["frames"] for r in rows] == [4, 2]
    assert rows[-1]["termination_reason"] == "user_stop"
    assert frames[-1] == (1, 1, True) and all(e.closed for e in envs)
    state = json.loads((out / "run-state.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert state["state"] == "interrupted" and state["ended_at"] >= state["started_at"]
    for data in (summary, state):
        assert [data[k] for k in ("completed", "errors", "interrupted", "pending", "planned")] == [1, 0, 1, 4, 6]
    assert summary["by_case"][0]["success_rate"] == 1.0
    assert summary["by_region"][0]["errors"] == 0
    assert not request_stop(out)


def test_select_case_and_episode_from_saved_recipe(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "make_environment", lambda *args, **kwargs: TestEnvironment())
    cfg = _recipe(tmp_path)
    out = runner.run_suite(cfg, output_dir=tmp_path / "case", cases=["lift=side"], writer_factory=FrameLog)
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(r["case"] == "side" for r in rows)
    state = json.loads((out / "run-state.json").read_text())
    assert state["planned"] == 3 and state["state"] == "completed"
    assert state["source_config"] == str(cfg.resolve())
    single = runner.run_suite(out / "resolved.yaml", output_dir=tmp_path / "one", episode_id=rows[1]["episode_id"],
                              writer_factory=FrameLog)
    assert json.loads((single / "episodes.jsonl").read_text()) == rows[1]
    replay_state = json.loads((single / "run-state.json").read_text())
    assert replay_state["source_config"] == str((out / "resolved.yaml").resolve())
    with pytest.raises(ValueError, match="Unknown"):
        runner.run_suite(cfg, cases=["lift=typo"], output_dir=tmp_path / "bad", writer_factory=FrameLog)
    with pytest.raises(ValueError, match="either"):
        runner.run_suite(cfg, cases=["lift=side"], episode_id=rows[1]["episode_id"], writer_factory=FrameLog)
    assert not (tmp_path / "bad").exists()


def test_stop_before_native_worker_starts_is_a_clean_interruption(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    from embodied_project.experiments.manifest import create_manifest
    create_manifest(out, "evaluation", runner.read_suite(_recipe(tmp_path)))
    (out / "stop.request").touch()
    runner.run_suite(_recipe(tmp_path), output_dir=out, workers=2)
    state = json.loads((out / "run-state.json").read_text())
    assert state["state"] == "interrupted" and state["pending"] == state["planned"]
    assert not (out / "episodes.jsonl").read_bytes()
