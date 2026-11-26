import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from embodied_project.data.trajectory import Trajectory
from embodied_project.evaluation.config import episodes
from embodied_project.experiments.manifest import create_manifest
from embodied_project.workbench.server import create_app
from embodied_project.workspace import write_json


def report(root, *, name="study", kind="evaluation", state="completed", parameters=None):
    directory = root / "outputs/evaluation" / name
    directory.mkdir(parents=True)
    job = {"task": "lift", "controller": "hold", "seeds": [10, 11], "grid": [1, 1],
           "cases": [{"name": "baseline"}], "parameters": parameters or {}}
    create_manifest(directory, kind, {"jobs": [job]}, title="同名实验", planned=2)
    write_json(directory / "run-state.json", {"state": state, "pid": os.getpid(), "completed": 2})
    rows = []
    for ep in episodes(job):
        target = Path("trajectories") / (ep["episode_id"] + ".npz")
        trace = Trajectory({"task": "lift", "joints": ["a"], "episode_id": ep["episode_id"]},
                           np.array([0., .05]), np.zeros((2, 1)), np.zeros((1, 1)))
        trace.save(directory / target)
        rows.append(dict(ep, status="success", steps=1, metrics={}, trajectory=target.as_posix()))
    (directory / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return directory, rows


def training(root, name, weights, **config):
    directory = root / "outputs/training" / name
    directory.mkdir(parents=True)
    create_manifest(directory, "training", {"task": "lift", "trainer": "test_trainer", **config}, title=name)
    write_json(directory / "run-state.json", {"state": "completed"})
    write_json(directory / "result.json", {"artifacts": {"weights": "model.bin"}})
    path = directory / "model.bin"
    path.write_bytes(weights)
    return path


@pytest.mark.parametrize("kind", ["evaluation", "capture"])
def test_manage_report_preserves_trajectory_annotations_and_removes_all_owned_files(tmp_path, kind):
    directory, episodes_ = report(tmp_path, kind=kind)
    key = "e~study"
    endpoint = "/api/runs/" + key
    trash = "/api/trash/" + key
    episode_id = episodes_[0]["episode_id"]
    trajectory = f"sim~study~{episode_id}"
    review = tmp_path / "outputs/review"
    review.mkdir()
    note = {"favorite": True, "tags": ["复看"], "note": "观察松爪时刻"}
    write_json(review / (trajectory + ".json"), note)
    neighbor = review / ("sim~study-extra~" + episode_id + ".json")
    write_json(neighbor, note)
    cache = tmp_path / ".tmp/workbench-video"
    cache.mkdir(parents=True)
    cached = cache / (trajectory + "-2.mp4")
    cached.write_bytes(b"export")
    (directory / "videos").mkdir()
    (directory / "videos/example.mp4").write_bytes(b"course video")
    client = create_app(tmp_path).test_client()

    changed = client.patch(endpoint, json={"title": "  课程复盘  "})
    assert changed.json == {"id": key, "title": "课程复盘"}
    assert client.get(endpoint).json["episodes"][0]["note"] == note["note"]
    assert client.get("/api/trajectories").json[0]["run_title"] == "课程复盘"
    assert client.get("/api/capabilities").json["datasets"][0]["label"] == "课程复盘"
    assert client.delete(trash, json={}).status_code == 404
    assert client.delete(endpoint, json={}).json == {"id": key}
    assert not directory.exists() and not cached.exists()
    assert client.get(endpoint).status_code == 404
    assert client.get("/api/trajectory/" + trajectory).status_code == 404
    assert client.get("/api/trajectories").json == [] and client.get("/api/runs").json == []
    assert client.get("/api/capabilities").json["datasets"] == []
    archived, = client.get("/api/trash").json
    assert archived["id"] == key and archived["kind"] == kind and archived["title"] == "课程复盘"
    assert archived["task_ids"] == ["lift"] and archived["policy_ids"] == ["hold"]
    assert client.post(trash + "/restore", json={}).json == {"id": key}
    assert (directory / "videos/example.mp4").read_bytes() == b"course video"
    assert (directory / "exports" / cached.name).read_bytes() == b"export"
    timeline = client.get("/api/trajectory/" + trajectory).json
    assert timeline["annotation"] == note and timeline["perturbation"]["name"] == "baseline"
    updated = dict(note, note="已验证")
    assert client.put(f"/api/trajectory/{trajectory}/annotation", json=updated).json == updated
    assert client.get(endpoint).json["episodes"][0]["note"] == "已验证"

    assert client.delete(endpoint, json={}).status_code == 200
    assert client.delete(trash, json={}).json == {"id": key}
    assert client.get("/api/trash").json == []
    assert not (tmp_path / "outputs/trash/evaluation/study").exists()
    assert not (review / (trajectory + ".json")).exists() and neighbor.is_file()
    assert client.post(trash + "/restore", json={}).status_code == 404


def test_management_rejects_active_runs_collisions_and_cross_origin_mutations(tmp_path):
    directory, _ = report(tmp_path, state="running")
    client = create_app(tmp_path).test_client()
    url = "/api/runs/e~study"
    assert client.delete(url, json={}).status_code == 409
    assert client.patch(url, json={"title": "新名称"}).status_code == 409
    assert client.patch(url, json={"title": "x"}, headers={"Origin": "https://localhost"}).status_code == 403
    assert client.delete(url).status_code == 415
    assert client.patch(url, json={"title": "   "}).status_code == 400
    assert client.delete("/api/runs/t~study", json={}).status_code == 400
    assert client.delete("/api/trash/e~..", json={}).status_code == 400

    write_json(directory / "run-state.json", {"state": "completed"})
    consumer = training(tmp_path, "consumer", b"x", dataset="outputs/evaluation/study")
    write_json(consumer.parent / "run-state.json", {"state": "running", "pid": os.getpid()})
    assert client.delete(url, json={}).status_code == 409
    write_json(consumer.parent / "run-state.json", {"state": "completed"})
    assert client.delete(url, json={}).status_code == 200
    directory.mkdir()
    (directory / "unrelated").write_text("keep")
    assert client.post("/api/trash/e~study/restore", json={}).status_code == 409
    assert client.delete("/api/trash/e~study", json={}).status_code == 200
    assert (directory / "unrelated").read_text() == "keep" and consumer.is_file()


def test_delete_with_a_locked_payload_can_be_retried(tmp_path, monkeypatch):
    report(tmp_path)
    client = create_app(tmp_path).test_client()
    assert client.delete("/api/runs/e~study", json={}).status_code == 200
    trash = "/api/trash/e~study"
    real_unlink = Path.unlink

    def occupied(path, *args, **kwargs):
        if path.name == "episodes.jsonl":
            raise PermissionError("test: open payload")
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", occupied)
        assert client.delete(trash, json={}).status_code == 409
    assert client.get("/api/trash").json[0]["purging"] is True
    assert client.post(trash + "/restore", json={}).status_code == 409
    assert client.delete(trash, json={}).status_code == 200
    assert client.get("/api/trash").json == []


def test_concurrent_removals_archive_one_copy(tmp_path):
    directory, _ = report(tmp_path)
    app = create_app(tmp_path)
    gate = Barrier(2)

    def remove():
        with app.test_client() as client:
            gate.wait(timeout=5)
            return client.delete("/api/runs/e~study", json={}).status_code

    with ThreadPoolExecutor(max_workers=2) as threads:
        calls = [threads.submit(remove) for _ in range(2)]
        assert sorted(call.result(timeout=5) for call in calls) == [200, 404]
    client = app.test_client()
    assert len(client.get("/api/trash").json) == 1
    assert client.post("/api/trash/e~study/restore", json={}).status_code == 200
    assert len(list((directory / "trajectories").glob("*.npz"))) == 2


def test_redirected_trash_folder_cannot_target_another_run(tmp_path):
    real, _ = report(tmp_path, name="leave-alone")
    archive = tmp_path / "outputs/trash/evaluation"
    archive.mkdir(parents=True)
    link = archive / "redirected"
    if os.name == "nt":
        # Directory junctions work on Windows without symlink privileges.
        import _winapi
        _winapi.CreateJunction(str(real), str(link))
    else:
        link.symlink_to(real, target_is_directory=True)
    try:
        client = create_app(tmp_path).test_client()
        assert client.delete("/api/trash/e~redirected", json={}).status_code == 400
        assert (real / "episodes.jsonl").is_file()
    finally:
        if os.name == "nt":
            link.rmdir()
        else:
            link.unlink()


def test_weight_lineage_requires_matching_task_content_and_origin(tmp_path):
    original = training(tmp_path, "chosen", b"weights")
    training(tmp_path, "copied", b"weights")
    digest = sha256(b"weights").hexdigest()
    direct = {"artifact": original.relative_to(tmp_path).as_posix(), "sha256": digest}
    directory, _ = report(tmp_path, parameters=direct)
    from embodied_project.experiments.lineage import training_sources
    spec = json.loads((directory / "run.json").read_bytes())
    jobs = spec["config"]["jobs"]
    def sources():
        return training_sources(tmp_path, jobs, spec["created_at"])

    published = sources()
    assert published == {"lift": {"id": "t~chosen", "title": "chosen"}}
    write_json(directory / "run.json", dict(spec, training_runs=published))
    jobs[0]["parameters"]["artifact"] = "configs/policies/lift.json"
    assert sources() == {}
    original.write_bytes(b"changed weights")
    assert sources() == {"lift": {"id": "t~copied", "title": "copied"}}
    jobs[0]["parameters"] = direct
    assert sources() == {}
    client = create_app(tmp_path).test_client()
    assert client.get("/api/runs/e~study").json["training_runs"] == published


def test_live_metadata_and_precise_csv_share_the_planned_ids(tmp_path):
    directory, rows = report(tmp_path, state="running")
    with (directory / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(rows[0]) + "\n")
    live = rows[1]
    replay = directory / "replays" / ("ep-" + live["episode_id"])
    replay.mkdir(parents=True)
    write_json(replay / "episode.json", live)
    (replay / "scene.npz").touch()
    client = create_app(tmp_path).test_client()
    item = next(r for r in client.get("/api/trajectories").json if r["title"] == live["episode_id"])
    for field in ("seed", "case", "cell", "task", "controller", "perturbation"):
        assert item[field] == live[field]
    with (directory / "episodes.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(live) + "\n")
    url = "/api/runs/e~study/csv"
    response = client.get(url, query_string={"episode_id": [live["episode_id"]] * 2})
    csv_row, = csv.DictReader(StringIO(response.data.decode("utf-8-sig")))
    assert csv_row["回合 ID"] == live["episode_id"]
    assert client.get(url, query_string={"episode_id": "absent"}).status_code == 400


def test_atomic_state_publication_retries_a_windows_reader(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    write_json(target, {"state": "running"})
    replace = Path.replace
    attempts = []

    def busy_once(source, destination):
        attempts.append(destination)
        if len(attempts) == 1:
            assert json.loads(target.read_bytes()) == {"state": "running"}
            error = PermissionError("test: reader has old handle")
            error.winerror = 5
            raise error
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", busy_once)
    write_json(target, {"state": "completed"})
    assert len(attempts) == 2 and json.loads(target.read_bytes())["state"] == "completed"
    assert list(tmp_path.glob("*.tmp")) == []
