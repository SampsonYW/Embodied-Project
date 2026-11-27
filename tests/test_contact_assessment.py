import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from embodied_project.strategies.hybrid.movement import SHAPE, model_data
from embodied_project.workspace import write_json


script = Path(__file__).resolve().parents[1] / "examples/assess_contact_learning.py"
spec = importlib.util.spec_from_file_location("assess_contact_learning", script)
assessment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assessment)


def protocol():
    return dict(task="stack", optimization_seeds=[419, 2027], checkpoints=[0, 4, 8],
                blind_monitor_seeds=list(range(946200, 946232)),
                develop_seeds=list(range(915600, 915612)), course_seeds=list(range(70500, 70520)))


def record_run(folder, *, updates, numbered, incomplete=False):
    folder.mkdir()
    weights = np.zeros(SHAPE)
    model = model_data("stack", {}, weights, 4, "reinforcement", parent_sha256="frozen-bc")
    write_json(folder / "initial.json", model)
    rows = []
    for attempt in range(9):
        partial = incomplete and attempt == 8
        accepted = attempt in updates
        if accepted:
            weights[0, 0, 0] = updates[attempt]
            model = dict(model, weights=weights.tolist())
            write_json(folder / f"proposal-{attempt:03}.json", model)
        elif attempt == 4:
            # The rejected artifact at the milestone must never enter blind rollouts.
            write_json(folder / "proposal-004.json", dict(model, weights=np.ones(SHAPE).tolist()))
        row = dict(attempt=attempt, accepted=accepted)
        if numbered and not partial:
            path = folder / f"retained-{attempt:03}.json"
            write_json(path, model)
            row["retained_sha256"] = assessment.digest(path)
        rows.append(json.dumps(row))
    (folder / "metrics.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    if incomplete and not numbered:
        (folder / "episodes.jsonl").write_text('{"attempt":8,"partial":true}\n', encoding="utf-8")
    write_json(folder / "candidate.json", model)


def test_full_study_reads_retained_snapshots_once_and_marks_partial(tmp_path, monkeypatch):
    plan = protocol()
    write_json(tmp_path / "protocol.json", plan)
    record_run(tmp_path / "control-419", updates={}, numbered=False)
    record_run(tmp_path / "control-2027", updates={}, numbered=True)
    record_run(tmp_path / "revised-419", updates={3: .25, 6: .5}, numbered=True)
    record_run(tmp_path / "revised-2027", updates={3: .25}, numbered=False, incomplete=True)
    calls = []

    class Runner:
        def __init__(self, root, device, workers, noise, stop):
            assert noise == .003

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def run(self, entries):
            calls.extend(entries)
            return [dict(seed=seed, success=(seed % 4 <= int(model["weights"][0][0][0] * 4)))
                    for model, seed in entries]

    monkeypatch.setattr(assessment, "Rollouts", Runner)
    report = json.loads(assessment.assess(tmp_path, tmp_path, "cpu", 1).read_bytes())
    assert len(calls) == report["physical_episodes"] == 32 * 3
    assert report["unique_policies"] == 3
    runs = report["checkpoints"]
    assert runs["revised-419"]["4"]["source_attempt"] == 3
    assert runs["revised-2027"]["8"] == {"status": "missing", "last_completed_attempt": 7}
    assert [runs["revised-419"][str(k)]["successes"] for k in (0, 4, 8)] == [8, 16, 24]
    by_stages = {(tuple(c["before"]), tuple(c["after"])): c for c in report["comparisons"]}
    final = by_stages[("control", 8), ("revised", 8)]
    assert final["pooled_by_layout"]["status"] == "missing"
    assert final["per_optimization_seed"]["419"]["gained_layouts"] == [s for s in plan["blind_monitor_seeds"] if s % 4 in (1, 2)]
    mid = by_stages[("revised", 0), ("revised", 4)]["pooled_by_layout"]
    assert mid["layouts"] == 32 and mid["delta_success_rate"] == .25


def test_missing_numbered_terminal_attempt_and_changed_pinned_snapshot(tmp_path):
    run = tmp_path / "run"
    record_run(run, updates={}, numbered=True, incomplete=True)
    assert assessment.read_run(run, "stack", [0, 4, 8], {})[8]["status"] == "missing"
    path = run / "retained-004.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="retained checksum mismatch"):
        assessment.read_run(run, "stack", [0, 4, 8], {})


def test_protocol_disjointness_and_training_seed_averaging():
    plan = protocol()
    plan["blind_monitor_seeds"][0] = plan["course_seeds"][0]
    with pytest.raises(ValueError, match="overlap"):
        assessment.validate_protocol(plan)
    # The same physical layout is won by one optimizer and lost by the other.
    result = assessment.paired([[0, 0], [1, 0]], [[1, 1], [0, 0]], [10, 11], [419, 2027])
    assert result["layout_mean_deltas"] == [0., .5]
    assert result["gained_layouts"] == [11] and result["lost_layouts"] == []
