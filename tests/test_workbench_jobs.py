"""The web launcher and its CLI worker exercise the same validated run contract."""
from pathlib import Path
import shutil
import sys
import time

import pytest

from embodied_project.workbench.server import create_app
from embodied_project.workspace import PROJECT_ROOT


def test_preflight_filters_and_atomic_recipe_edits(tmp_path):
    configs = tmp_path / "configs/evaluation"
    configs.mkdir(parents=True)
    path = configs / "smoke.yaml"
    original = "jobs:\n  - task: lift\n    controller: hold\n    seeds: [0]\n    max_steps: 3\n    cases: [{name: baseline}]\n"
    path.write_text(original, encoding="utf-8")
    client = create_app(tmp_path).test_client()
    base = {"kind": "evaluation", "recipe_text": original}
    response = client.post("/api/validate", json=dict(base, selection={"cases": ["lift=baseline"]}))
    assert response.json["planned"] == 1
    bad = client.post("/api/validate", json=dict(base, selection={"cases": ["lift=absent"]}))
    assert bad.status_code == 400
    info, = client.get("/api/recipes").json
    edited = original.replace("max_steps: 3","max_steps: 5")
    assert client.put("/api/recipes/smoke", json={"version": info["version"], "text": edited}).status_code == 200
    assert client.put("/api/recipes/smoke", json={"version": info["version"], "text": original}).status_code == 409
    assert path.read_text(encoding="utf-8") == edited
    assert client.put("/api/recipes/..%2Foutside", json={"text": original}).status_code in (400,404,405)


def wait_for(client, key, predicate):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get("/api/runs/" + key)
        assert response.status_code == 200
        row = response.json
        if predicate(row):
            return row
        assert row["state"] != "error", row
        time.sleep(0.05)
    pytest.fail(f"Worker did not reach the expected state: {row}")


def test_registered_trainer_runs_in_a_real_process_and_can_stop(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    config = tmp_path / "configs"
    config.mkdir()
    module = "test_workbench_training_provider"
    (config / "plugins.yaml").write_text(f"trainers: {{fixture: '{module}:spec'}}", encoding="utf-8")
    (tmp_path / (module + ".py")).write_text(
        "import time\nfrom embodied_project.training import TrainerSpec\n"
        "def train(ctx, options):\n"
        "    ctx.report(0, example=1.0)\n"
        "    while options['wait'] and not ctx.stop_requested(): time.sleep(0.02)\n"
        "    (ctx.directory/'sample.txt').write_text('ok')\n"
        "    return {'sample':'sample.txt'}\n"
        "spec=TrainerSpec('fixture','Fixture',train,schema={'wait':{'type':'boolean','default':False}})\n",
        encoding="utf-8")
    client = create_app(tmp_path).test_client()
    assert client.get("/api/capabilities").json["trainers"][0]["id"] == "fixture"
    recipe = {"kind": "training", "config": {"trainer": "fixture","task":"lift"}}
    try:
        for waiting in (False, True):
            recipe["config"]["parameters"] = {"wait": waiting}
            submitted = client.post("/api/runs", json=recipe)
            assert submitted.status_code == 202, submitted.json
            key = submitted.json["id"]
            if waiting:
                wait_for(client, key, lambda r: bool(r["metrics"]))
                assert client.post(f"/api/runs/{key}/stop", json={}).status_code == 200
            finished = wait_for(client, key, lambda r: r["state"] in ("completed","interrupted"))
            assert finished["state"] == ("interrupted" if waiting else "completed")
            assert finished["metrics"] == [{"step":0,"metrics":{"example":1.0}}]
            assert client.get(f"/api/runs/{key}/artifact/sample").data == b"ok"
            assert finished["environment"]["python"]
    finally:
        sys.modules.pop(module, None)


def test_index_requires_a_current_run_manifest(tmp_path):
    folder = tmp_path / "outputs/evaluation/unregistered"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text("{}")
    client = create_app(tmp_path).test_client()
    assert client.get("/api/runs").json == []
    assert client.get("/api/runs/e~unregistered").status_code == 404


def test_evaluation_worker_executes_the_manifest_from_its_http_submission(tmp_path):
    robot = Path("assets/robots/so101")
    shutil.copytree(PROJECT_ROOT / robot, tmp_path / robot)
    client = create_app(tmp_path).test_client()
    job = {"task": "lift", "controller": "hold", "seeds": [2], "max_steps": 1,
           "cases": [{"name": "baseline"}]}
    response = client.post("/api/runs", json={"kind": "evaluation", "config": {"jobs": [job]}})
    assert response.status_code == 202
    run = wait_for(client, response.json["id"], lambda row: row["state"] == "completed")
    assert run["summary"]["completed"] == 1
    source = Path(run["control"]["source_config"])
    assert source.name == "run.json" and source.is_file()
    assert run["request"]["config"] == run["config"]
    assert run["config"]["jobs"][0]["recording"] == "trajectory"
    timeline = client.get("/api/trajectory/" + run["episodes"][0]["trajectory_id"]).json
    assert timeline["cameras"] == ["front", "right_wrist"] and timeline["orbit"]
    assert timeline["view_source"] == "recorded_poses" and len(timeline["times"]) == 2
    job["recording"] = "none"
    assert client.post("/api/validate", json={"kind": "evaluation", "config": {"jobs": [job]}}).status_code == 400
