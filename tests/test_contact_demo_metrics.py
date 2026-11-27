from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.conventions import JOINT_NAMES
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.hybrid import demonstrations as demos
from embodied_project.strategies.hybrid.movement import SHAPE
from embodied_project.tasks import TASKS


def test_data_fingerprint_binds_paths_and_raw_shard_bytes(tmp_path):
    sources = {"videos/wrist/clip.mp4": b"clip", "data/shard.parquet": b"joints", "meta/info.json": b"{}"}
    for name, data in sources.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    expected = sha256("".join(f"{digest(tmp_path / n)}  {n}\n" for n in sorted(sources)).encode()).hexdigest()
    assert demos.data_fingerprint(tmp_path) == expected
    (tmp_path / "log.txt").write_text("generated separately", encoding="utf-8")
    assert demos.data_fingerprint(tmp_path) == expected
    for name in sources:
        path = tmp_path / name
        path.write_bytes(sources[name] + b"x")
        assert demos.data_fingerprint(tmp_path) != expected
        path.write_bytes(sources[name])
    old = tmp_path / "videos/wrist/clip.mp4"
    old.rename(old.with_name("renamed.mp4"))
    assert demos.data_fingerprint(tmp_path) != expected


def test_hold_uses_unclipped_synchronized_measurements_and_reports_joint_bounds(monkeypatch):
    task = TASKS["stack"]
    action = np.zeros((5, 6))
    action[:, 0] = [0., .3, .15, .05, .08]
    measured = action.copy()
    measured[:, 0] -= 1.
    scale = np.array([2., 3., 4., 5., 6., 7.])
    offset = np.arange(6.) * 10

    class Data:
        layout = task

        def read_joints(self, ident):
            return np.arange(5) / 10, (measured + offset) * scale, (action + offset) * scale

        def synchronized_frames_at(self, ident, cameras, indices):
            for i in indices:
                yield i, {"right_wrist": np.zeros((6, 6, 3), dtype=np.uint8)}

    monkeypatch.setattr(demos, "control_frames", lambda times, count: np.arange(count))
    monkeypatch.setattr(demos, "contact_segments", lambda gripper, task: {1: (0, 4)})
    detector = SimpleNamespace(measure=lambda batch: np.zeros((len(batch), 2, 4)))
    samples = demos.episode_samples(Data(), 2, SimpleNamespace(scale=scale), detector, 2)
    assert len(samples) == 4
    assert all(np.isclose(row[4][0], 1.) and abs(row[1][0, 6]) == 3. for row in samples)
    report = demos.score(samples, np.zeros(SHAPE))["descend"]
    nominal = np.minimum(1., np.arange(1, 5) / (4 * .78)) * .08
    residuals = np.abs(action[1:, 0] - nominal)
    joint = report["by_joint"][JOINT_NAMES[0]]
    assert joint["hold_position_mae_rad"] == pytest.approx(1.)
    assert report["hold_position_mae_rad"] == pytest.approx(1/6)
    assert joint["demo_waypoint_interpolation_mae_rad"] == pytest.approx(residuals.mean())
    assert joint["imitation_mae_rad"] == pytest.approx(residuals.mean())
    assert joint["target_outside_residual_bounds_fraction"] == pytest.approx(np.mean(residuals > demos.LIMITS_RAD[0]))
    assert joint["residual_clipping_floor_mae_rad"] == pytest.approx(np.maximum(residuals - demos.LIMITS_RAD[0], 0.).mean())
    assert all(report["by_joint"][name]["hold_position_mae_rad"] == 0. for name in JOINT_NAMES[1:])
    np.testing.assert_array_equal(demos.regression(samples, .5), demos.regression([row[:4] for row in samples], .5))
