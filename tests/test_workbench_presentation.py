"""Published course cards and replay labels must identify the actual evaluated policy."""
import json
import shutil

from embodied_project.workbench.course_results import course_results
from embodied_project.workbench.report_data import actor_provenance, job_policy
from embodied_project.workbench.server import create_app
from embodied_project.workspace import PROJECT_ROOT


def test_course_card_report_and_replay_agree():
    client = create_app().test_client()
    cards = client.get("/api/course").json["tasks"]
    directory = {r["id"]: r for r in client.get("/api/runs?scope=reports").json}
    assert {k: (r["successes"], r["completed"]) for k, r in cards.items()} == {
        "lift": (49, 50), "stack": (40, 50), "sort": (41, 50)}
    for task, card in cards.items():
        run = client.get("/api/runs/" + card["id"]).json
        policy = run["report_policies"][task]
        assert directory[card["id"]]["report_policies"][task] == policy
        assert all(r["actor_sha256"] == policy["sha256"] for r in run["episodes"])
        assert ("强化学习" if task == "sort" else "模仿学习") in policy["label"]
        for status in ("success", "failure"):
            example = card[status]
            episode = next(r for r in run["episodes"] if r["trajectory_id"] == example["id"])
            replay = client.get("/api/trajectory/" + example["id"]).json
            assert episode["status"] == status and example["frame"] < len(replay["times"])
            assert replay["policy"]["label"] == policy["label"]
            assert replay["configured_case"]["camera_profile"] == "native_course_rgb_nominal_v1"


def test_unpublished_actor_keeps_its_recorded_description():
    actors = actor_provenance(PROJECT_ROOT)
    capture = {"metric_contact": {"label": "captured controller"}}
    job = {"task": "sort", "controller": "metric_contact", "parameters": {"sha256": "another-actor"}}
    assert job_policy(job, capture, actors) == {
        "id": "metric_contact", "label": "captured controller", "sha256": "another-actor"}


def test_course_page_does_not_substitute_a_strong_or_archived_report(tmp_path):
    source = PROJECT_ROOT / "outputs/evaluation"
    target = tmp_path / "outputs/evaluation"
    target.mkdir(parents=True)
    index = json.loads((source / "index.json").read_bytes())
    strong = index["lift"]["strong"]
    shutil.copytree(source / strong["directory"], target / strong["directory"],
                    ignore=shutil.ignore_patterns("trajectories"))
    index["lift"]["normal"] = strong
    (target / "index.json").write_text(json.dumps(index), encoding="utf8")
    assert course_results(tmp_path)["tasks"] == {"lift": None, "stack": None, "sort": None}
