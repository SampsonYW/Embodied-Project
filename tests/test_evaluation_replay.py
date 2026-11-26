"""Live/offline replay must preserve camera order, terminal frames and world poses."""
import os

import gymnasium as gym
import numpy as np

import embodied_project.sim
from embodied_project.replay import Replay, available_episodes
from embodied_project.sim.recording import CameraRecorder as ReplayWriter


def test_replay_keeps_terminal_frame_and_can_orbit_after_environment_closes(tmp_path):
    episode = {"episode_id": "sort-pair-1"}
    writer = ReplayWriter(tmp_path)
    with gym.make("SO101Sort-v0") as env:
        obs, _ = env.reset(seed=3)
        # Deterministic sensor fixture isolates the replay format from the GPU.
        for index, rgb in enumerate(obs["images"].values(), start=1):
            rgb[:] = 45 * index
            rgb[::2, ::3, 0] += 1
        obs["camera_mask"][:] = 1
        writer(episode, env, 0, obs, {})
        live = Replay(tmp_path, episode["episode_id"])
        assert live.steps == (0,)
        writer(episode, env, 1, obs, {})
        obs["timestamp_s"] = 0.1
        writer(episode, env, 2, obs, {"episode_end": True})
    live.refresh()
    assert available_episodes(tmp_path) == ["sort-pair-1"]
    assert live.steps == (0, 1, 2)
    assert writer.finalize(episode["episode_id"]) == {"path": "replays/ep-sort-pair-1", "frames": 3}
    assert live.cameras == ("front", "left_wrist", "right_wrist")
    frame = live.read(2)
    assert frame.time_s == 0.1
    for name, image in frame.images.items():
        np.testing.assert_array_equal(np.asarray(image), obs["images"][name])
    side = np.asarray(live.orbit(frame, 70, 18, 1))
    top = np.asarray(live.orbit(frame, 0, 85, 1))
    assert side.shape == top.shape == (420, 640, 3)
    assert np.any(side != top)


def test_workbench_follows_published_frames_until_recording_finishes(tmp_path):
    from embodied_project.workbench.server import create_app
    from embodied_project.workspace import write_json

    folder = tmp_path / "outputs/evaluation/live"
    folder.mkdir(parents=True)
    from embodied_project.experiments.manifest import create_manifest
    create_manifest(folder, "evaluation", {"jobs": [{"task": "lift", "controller": "scripted"}]}, planned=1)
    state = {"state": "running", "planned": 1, "pid": os.getpid()}
    write_json(folder / "run-state.json", state)
    episode = {"episode_id": "lift--current"}
    writer = ReplayWriter(folder)
    client = create_app(tmp_path).test_client()
    key = "sim~live~lift--current"
    url = "/api/trajectory/" + key
    with gym.make("SO101Lift-v0") as env:
        obs, _ = env.reset(seed=0)
        obs["camera_mask"][:] = 1
        writer(episode, env, 0, obs, {})
        assert client.get("/api/runs/e~live").json["recordings"] == [{"episode": "lift--current", "id": key}]
        first = client.get(url).json
        assert first["live"] and len(first["times"]) == 1
        obs["timestamp_s"] = first["times"][0] + 0.05
        writer(episode, env, 1, obs, {})
        second = client.get(url).json
        assert second["live"] and len(second["times"]) == 2
        assert client.get(url + "/frame/1/front").mimetype == "image/png"
        mesh = client.get(url + "/scene").json
        assert len(mesh["owners"]) == len(mesh["vertices"])
        assert len(mesh["faces"]) == len(mesh["colors"])
        encoded = client.get(url + "/poses/1")
        assert encoded.mimetype == "application/octet-stream"
        matrices = np.frombuffer(encoded.data, dtype="<f4").reshape(-1, 4, 4).transpose(0, 2, 1)
        np.testing.assert_array_equal(matrices, Replay(folder, episode["episode_id"]).read(1).poses)
    writer.finalize(episode["episode_id"])
    write_json(folder / "run-state.json", dict(state, state="completed"))
    assert client.get(url).status_code == 404  # Complete recordings publish their trajectory before closing.
