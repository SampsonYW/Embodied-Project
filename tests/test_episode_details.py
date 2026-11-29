import csv
import json
from io import StringIO

from embodied_project.experiments.manifest import create_manifest
from embodied_project.workbench.server import create_app


def test_csv_filters_current_episodes_and_exports_display_units(tmp_path):
    row = dict(episode_id="lift--front_shift--x0-y0-s0", task="lift", case="front_shift",
               layout_id="x0-y0-s0", cell=[0, 0], seed=0, steps=200, status="failure",
               termination_reason="time_limit", metrics={"max_cube_bottom_height_m":0.031},
               perturbation={"mounts":{"front":{"translation_mm":[0,5,0]}}})
    folder = tmp_path / "outputs/evaluation/trial"
    folder.mkdir(parents=True)
    create_manifest(folder, "evaluation", {"jobs": [{"task": "lift", "controller": "hold"}]}, planned=2)
    replay = folder / "replays" / ("ep-" + row["episode_id"])
    replay.mkdir(parents=True)
    import numpy as np
    np.savez(replay / "scene.npz", times=np.arange(201))
    row["replay"] = {"frames": 201}
    second = dict(row, episode_id="other", seed=10, status="error")
    (folder/"episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (row, second)))
    client = create_app(tmp_path).test_client()
    data = client.get("/api/runs/e~trial/csv?seed=0&status=failure").data
    assert data.startswith(b"\xef\xbb\xbf")
    record, = csv.DictReader(StringIO(data.decode("utf-8-sig")))
    assert record["结果"] == "超时"
    assert record["有录像"] == "是"
    assert record["最高底高 (cm)"] == "3.1"
    assert json.loads(record["扰动参数"]) == row["perturbation"]
