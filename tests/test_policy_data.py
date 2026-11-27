import json
from pathlib import Path

import numpy as np
import pytest

from embodied_project.data.adapters import JointCalibration, action_at_time, course_input, sim_action, sim_input
from embodied_project.tasks import TASKS


def test_live_views_and_dual_arm_order():
    layout = TASKS["sort"]
    colors = {c: np.full((12, 16, 3), i, np.uint8) for i, c in enumerate(layout.cameras)}
    left, right = np.arange(6), np.arange(6, 12)
    obs = {"images": colors, "state": {"left_arm": left, "right_arm": right}}
    sample = course_input(layout, obs)
    np.testing.assert_array_equal([v[0, 0, 0] for v in sample["images"].values()], [0, 1, 2])
    np.testing.assert_array_equal(sample["state"], np.arange(12))
    obs["state"] = {"arm": np.arange(12)}
    np.testing.assert_array_equal(course_input(layout, obs)["state"], sample["state"])
    obs["state"] = {"arm": left}
    with pytest.raises(ValueError, match="12 finite joint"):
        course_input(layout, obs)


def test_sim_calibration_single_arm_and_timing():
    layout = TASKS["lift"]
    rgb = np.full((12, 16, 3), [12, 35, 42], np.uint8)
    right = np.linspace(-1, 1, 6, dtype=np.float32)
    calibration = JointCalibration((1, -2, 3, 4, -5, 6), (1, 1, 2, 2, 3, 3))
    obs = {"images": {"front": rgb, "right_wrist": rgb}, "task_id": "lift",
           "camera_mask": [1, 0, 1], "arm_control_mask": [0, 1],
           "joint_position": np.stack((np.zeros(6), right))}
    sim = sim_input(layout, obs, calibration)
    real = course_input(layout, {"images": {"front": rgb, "wrist": rgb},
                                 "state": {"right_arm": right * calibration.scale + calibration.offset}})
    np.testing.assert_array_equal(real["state"], sim["state"])
    for name in layout.cameras:
        np.testing.assert_array_equal(real["images"][name], sim["images"][name])
    target = sim_action(layout, sim["state"], calibration)
    np.testing.assert_array_equal(target[0], np.zeros(6))
    np.testing.assert_allclose(target[1], right, atol=1e-6)
    obs["camera_mask"][2] = 0
    with pytest.raises(ValueError, match="rendering"):
        sim_input(layout, obs, calibration)
    chunk = np.arange(8)
    assert [action_at_time(chunk, t / 20, 30) for t in range(6)] == [0, 1, 3, 4, 6, 7]
    with pytest.raises(IndexError):
        action_at_time(chunk, 8 / 30, 30)


def write_recordings(root, task):
    av = pytest.importorskip("av")
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    meta = root / "meta/episodes/chunk-000"
    meta.mkdir(parents=True)
    layout = TASKS[task]
    fields = layout.joint_fields
    features = {"action": {"names": fields[::-1]}, "observation.state": {"names": fields}}
    rows, frames = [], []
    for episode in range(3):
        rows.append({"episode_index": episode, "tasks": [task], "length": 3,
                     "data/chunk_index": 0, "data/file_index": 0})
        for i in range(3):
            values = np.arange(len(fields)) + 100 * episode + i
            frames.append({"episode_index": episode, "frame_index": i, "timestamp": i / 30,
                           "action": (values + 10)[::-1].tolist(), "observation.state": values.tolist()})
    for camera_index, camera_name in enumerate(layout.cameras):
        camera = layout.course_camera(camera_name)
        key = f"observation.images.{camera}"
        features[key] = {"info": {"video.fps": 30}}
        path = root / "videos" / key / "chunk-000/file-000.mp4"
        path.parent.mkdir(parents=True)
        # Wrist video has an extra leading frame and a different brightness range.
        with av.open(str(path), "w") as video:
            stream = video.add_stream("mpeg4", rate=30)
            stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
            for i in range(9 + camera_index):
                value = 20 + 10 * i + 60 * camera_index
                rgb = np.full((24, 32, 3), value, np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                    video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
        for episode, row in enumerate(rows):
            prefix = f"videos/{key}/"
            first = 3 * episode + camera_index
            row.update({prefix + "chunk_index": 0, prefix + "file_index": 0,
                        prefix + "from_timestamp": first / 30, prefix + "to_timestamp": (first + 3) / 30})
    info = {"codebase_version": "v3.0", "fps": 30, "total_episodes": 3, "features": features,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}
    (root / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(pa.Table.from_pylist(rows), meta / "file-000.parquet")
    data = root / "data/chunk-000"
    data.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(frames[::-1]), data / "file-000.parquet")



def test_sharded_episode_alignment_and_train_only_statistics(tmp_path):
    pytest.importorskip("av")
    pytest.importorskip("pyarrow")
    from embodied_project.data.eai import EaiDataset, split_episodes

    root = tmp_path / "lift"
    write_recordings(root, "lift")
    dataset = EaiDataset(root, task="lift")
    cameras = dataset.layout.cameras
    reference = dict(dataset.synchronized_frames(1, cameras))
    for indices in ([0, 2], [1, 2]):
        selected = list(dataset.synchronized_frames_at(1, cameras, indices))
        assert [idx for idx, _ in selected] == indices
        for idx, frames in selected:
            for camera in cameras:
                np.testing.assert_array_equal(frames[camera], reference[idx][camera])
    with pytest.raises(ValueError, match="increasing"):
        list(dataset.synchronized_frames_at(1, cameras, [1, 0]))
    split = split_episodes(dataset.episodes)
    assert sorted(i for group in split.values() for i in group) == [0, 1, 2]
    assert split == split_episodes([2, 0, 1])
    stats = dataset.train_statistics([0])
    np.testing.assert_array_equal(stats["action_mean"], np.arange(6) + 11)
    np.testing.assert_array_equal(stats["state_mean"], np.arange(6) + 1)
    episode = dataset.read_episode(1)
    np.testing.assert_array_equal(episode.actions[1], np.arange(6) + 111)
    np.testing.assert_array_equal(episode.transition(1)["next_state"], np.arange(6) + 102)
    assert episode.times[1] == pytest.approx(1 / 30)
    for camera, expected in zip(dataset.layout.cameras, [60, 130]):
        image = next(dataset.video_frames(1, camera, start_frame=1))
        assert abs(int(image[0, 0, 0]) - expected) <= 4
