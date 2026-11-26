"""Exercise each entry point with unrelated or removed plugins."""
import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest
import yaml

from embodied_project.workbench.server import create_app


def register(root, **groups):
    folder = root / "configs"
    folder.mkdir(exist_ok=True)
    (folder / "plugins.yaml").write_text(yaml.safe_dump(groups), encoding="utf-8")


def test_training_evaluation_and_review_can_run_independently(tmp_path, monkeypatch):
    from embodied_project.training.runner import run_training
    from embodied_project.evaluation.runner import run_suite

    monkeypatch.syspath_prepend(str(tmp_path))
    trainer = tmp_path / "independent_learner.py"
    trainer.write_text(dedent("""
        from embodied_project.training import TrainerSpec
        def run(context, options):
            context.report(0, loss=0.25)
            (context.directory / "value.bin").write_bytes(b"v")
            return {"encoder": "value.bin"}
        spec = TrainerSpec("learn", "独立训练器", run, reporting={"metrics": {"loss": {"label": "拟合误差"}}})
    """), encoding="utf-8")
    register(tmp_path, trainers={"learn": "independent_learner:spec"}, policies={"broken": "missing_policy:spec"})
    client = create_app(tmp_path).test_client()
    assert [t["id"] for t in client.get("/api/capabilities?kind=training").json["trainers"]] == ["learn"]
    run_training({"trainer": "learn", "task": "lift"}, output_dir=tmp_path / "outputs/training/first", root=tmp_path)

    policy = tmp_path / "independent_controller.py"
    policy.write_text(dedent("""
        from embodied_project.policy import PolicySpec
        class Actor:
            def __call__(self, obs):
                assert not obs.get("images")
                self.diagnostics = {"custom_score": 0.75, "flags": ["closed", "idle"]}
                return obs["joint_position"].copy()
        def build(context, params):
            assert context.cube_pose is None
            return Actor()
        spec = PolicySpec("actor", "独立控制器", build, reporting={
            "diagnostics": {"custom_score": {"label": "自定义读数", "format": "percent"}}})
    """), encoding="utf-8")
    register(tmp_path, trainers={"broken": "missing_trainer:spec"},
             policies={"actor": "independent_controller:spec", "broken": "missing_policy:spec"})
    options = client.get("/api/capabilities?kind=evaluation").json
    assert "actor" in {p["id"] for p in options["policies"]} and options["trainers"] == []
    assert [item["id"] for item in options["unavailable"]] == ["broken"]
    run_suite({"jobs": [{"task": "lift", "controller": "actor", "seeds": [7], "max_steps": 2, "recording": "full",
                         "cases": [{"name": "baseline"}]}]}, output_dir=tmp_path / "outputs/evaluation/trial", root=tmp_path)
    for path in (trainer, policy, tmp_path / "configs/plugins.yaml"):
        path.unlink()

    # Open the copied reports in a fresh reader that cannot import any execution layer.
    result = subprocess.run([sys.executable, "-B", "-c", dedent("""
        from pathlib import Path
        import sys
        class ReaderOnly:
            def find_spec(self, name, *args):
                unavailable = ("embodied_project." + group for group in
                    ("plugins", "policy", "perception", "controllers", "strategies", "training", "sim",
                     "evaluation.runner", "evaluation.config", "evaluation.sampling", "experiments.lineage"))
                if any(name == x or name.startswith(x + ".") for x in unavailable):
                    raise AssertionError(name)
        sys.meta_path.insert(0, ReaderOnly())
        from embodied_project.workbench.server import create_app
        client = create_app(Path(sys.argv[1])).test_client()
        assert client.get("/api/catalog").status_code == 200
        assert len(client.get("/api/runs?scope=reports").json) == 1
        run = client.get("/api/runs/e~trial").json
        record, = run["episodes"]
        assert run["summary"]["completed"] == 1 and "custom_score" not in record["metrics"]
        assert record["diagnostics"] == {"custom_score": 0.75, "flags": ["closed", "idle"]}
        assert run["environment"]["policies"]["actor"]["diagnostics"]["custom_score"]["format"] == "percent"
        assert client.get("/api/runs/e~trial/csv").status_code == 200
        trace, = client.get("/api/trajectories").json
        assert trace["controller_label"] == "独立控制器"
        assert len(client.get("/api/trajectory/" + trace["id"]).json["times"]) == 3
        assert client.get("/api/trajectory/" + trace["id"] + "/frame/1/front").mimetype == "image/png"
        assert client.get("/api/trajectory/" + trace["id"] + "/poses/1").status_code == 200
        training = client.get("/api/runs/t~first").json
        assert training["environment"]["trainer"]["metrics"]["loss"]["label"] == "拟合误差"
        assert client.get("/api/runs/t~first/artifact/encoder").data == b"v"
    """), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
def test_replacing_the_entire_pose_estimator_in_control_and_training(tmp_path, monkeypatch, task):
    from embodied_project.conventions import CAMERA_INDEX
    from embodied_project.perception.estimators import estimator_spec
    from embodied_project.policy import PolicyContext, policies
    from embodied_project.sim.scenarios import make_environment
    from embodied_project.strategies.tabletop.residual import Residual
    from embodied_project.strategies.tabletop.training import Trial, rollout

    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "independent_wrist.py").write_text(dedent("""
        import numpy as np
        from embodied_project.perception.estimators import EstimatorSpec, PlanarPose
        from embodied_project.conventions import CAMERA_INDEX
        class Wrist:
            cameras = ("right_wrist",)
            def estimate(self, obs, objects, diagnostics):
                assert set(obs["images"]) == {"right_wrist"}
                assert obs["camera_mask"][CAMERA_INDEX["right_wrist"]]
                assert obs["images"]["right_wrist"].ndim == 3
                diagnostics["seen"] = list(objects)
                xy = {"red": [0.24462, -0.21019], "green": [0.16475, -0.24440]}
                return {key: PlanarPose(np.array(xy[key]), 0.) for key in objects}
        spec = EstimatorSpec("wrist", Wrist, "腕部估计", diagnostics={"seen": {"label": "识别对象"}})
    """), encoding="utf-8")
    register(tmp_path, pose_estimators={"wrist": "independent_wrist:spec", "outline": "missing_outline:spec"},
             policies={"tabletop_residual": "embodied_project.strategies.tabletop.plugin:residual"})
    model = tmp_path / "chosen.json"
    Residual(estimator="wrist").save(model, task)
    spec = policies(tmp_path)["tabletop_residual"]
    options = spec.configure(task, {"artifact": model.name}, tmp_path)
    actor = spec.build(PolicyContext(task, root=tmp_path), options)
    assert spec.components(task, options, tmp_path)[0]["label"] == "腕部估计"
    with make_environment(task, cameras=True, on_demand=True, max_steps=1) as env:
        obs, _ = env.reset(seed=6)
        assert actor.required_cameras == ("right_wrist",)
        obs["images"] = env.unwrapped.capture_images(actor.required_cameras)
        obs["camera_mask"][CAMERA_INDEX["right_wrist"]] = 1
        assert np.isfinite(actor(obs)).all()
        assert actor.diagnostics["seen"] == (["red", "green"] if task == "stack" else ["red"])
        reward, _, steps = rollout(env, task, Residual().weights, Trial(6, (0., 0.), (1., 1., 1.), 42),
                                   lambda: False, 0.003, estimator_spec("wrist", tmp_path).build)
        assert steps == 1 and np.isfinite(reward)
