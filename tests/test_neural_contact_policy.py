import numpy as np
import pytest
import torch

from embodied_project.strategies.neural_contact.model import (
    ACTION_LIMITS, ContactActor, decode_action, encode_action, frame, load_actor, save_actor, window,
)
from embodied_project.strategies.neural_contact.policy import ContactPolicy


def test_causal_windows_include_all_axes_and_model_roundtrip(tmp_path):
    actor = ContactActor().eval()
    assert sum(p.numel() for p in actor.parameters()) == 306060
    z = np.zeros(6, dtype=np.float32)
    q = np.array([.2, .2, .1, .4, -.1, .45], dtype=np.float32)
    action = np.array([.2, -.3, .4, -.1, .2, -.25], dtype=np.float32)
    target = decode_action(q, action)
    np.testing.assert_allclose(target, q + ACTION_LIMITS * action, atol=1e-6)
    np.testing.assert_allclose(encode_action(q, target), action, atol=1e-6)
    np.testing.assert_allclose(encode_action(q + 2, target + 2), action, atol=1e-6)
    geometry = np.arange(28, dtype=np.float32).reshape(2, 2, 7)
    first = frame(geometry, q, q, z, "stack", "right", "pick", 0)
    second = frame(geometry, target, q, action, "stack", "right", "pick", 1)
    seq = window([first, second])
    np.testing.assert_array_equal(seq, [first, first, first, second])
    np.testing.assert_array_equal(first[:28], geometry.ravel())
    np.testing.assert_allclose(second[28:34], target - q)
    np.testing.assert_array_equal(second[34:40], action)
    assert second[-1] == pytest.approx(1 / 50)
    batch = frame(np.stack([geometry] * 2), np.stack([q, target]), q, np.stack([z, action]),
                  "stack", "right", "pick", np.arange(2))
    np.testing.assert_array_equal(batch, [first, second])
    tensor = torch.from_numpy(seq[None])
    sample, logp = actor.sample(tensor)
    assert sample.shape == (1, 6) and logp.shape == (1,) and torch.isfinite(logp).all()
    (sample.sum() + logp.sum()).backward()
    assert actor.mean.weight.grad is not None and actor.log_std.weight.grad is not None
    path = save_actor(tmp_path / "actor.pt", actor, task="stack", vision="detector.pt",
                      vision_sha256="known", stage="bc", parent_sha256="source", camera_stride=2)
    reloaded, meta = load_actor(path, task="stack", vision_sha256="known")
    assert meta["parent_sha256"] == "source" and meta["camera_stride"] == 2
    torch.testing.assert_close(reloaded(tensor), actor(tensor), rtol=0, atol=0)
    with pytest.raises(ValueError, match="mismatch"):
        load_actor(path, vision_sha256="different")


class Planner:
    def __init__(self):
        self.reset()

    def reset(self):
        self.index, self.tick = 1, 0
        self.command = np.zeros((2, 6), dtype=np.float32)
        self.command[0] = .3
        self.diagnostics = {}
        self.starts = []

    @property
    def motion_phase(self):
        return ("right", self.index, self.tick, 2) if self.index <= 6 else None

    required_cameras = ()

    def __call__(self, obs):
        assert self.index == 4
        self.starts.append(self.command.copy())
        self.index += 1
        return self.command.copy()


class Detector:
    def __init__(self):
        self.calls = 0

    def measure(self, rgb):
        assert rgb.shape == (2, 3, 96, 128)
        np.testing.assert_array_equal(rgb[:, 0, 0, 0], [10, 20])
        self.calls += 1
        return np.full((2, 2, 7), self.calls, dtype=np.float32)


def test_contact_bypasses_all_planner_commands_and_resumes_from_measured_pose():
    planner, detector = Planner(), Detector()
    policy = ContactPolicy(planner, detector, None, "stack", camera_stride=2)
    images = {name: np.full((48, 64, 3), level, np.uint8)
              for name, level in (("front", 10), ("right_wrist", 20))}
    issued = np.array([.2, .3, .15, .2, .1, -.2], np.float32)
    policy.override = lambda decision: issued
    q = np.full((2, 6), .25, dtype=np.float32)
    for i in range(6):
        expected = tuple(images) if i % 2 == 0 else ()
        assert policy.required_cameras == expected
        obs = {"joint_position": q.copy(), "images": {k:images[k] for k in expected}}
        step = policy.prepare(obs)
        assert step is policy.prepare(obs) and step.phase == 1 + i // 2 and step.tick == i
        assert step.skill == "pick" and step.window.shape == (4, 48)
        np.testing.assert_array_equal(step.window[-1, :28], 1 + i // 2)
        np.testing.assert_array_equal(step.window[-1, 34:40], issued if i else np.zeros(6))
        result = policy.act(obs)
        np.testing.assert_allclose(result[1], decode_action(q[1], issued))
        np.testing.assert_allclose(result[0], .3)
        q[1, 0] += .01
    assert detector.calls == 3 and not planner.starts
    obs = {"joint_position": q.copy(), "images": {}}
    assert policy.prepare(obs) is None
    assert policy.prepare(obs) is None and planner.index == 4
    policy(obs)
    np.testing.assert_array_equal(planner.starts[0][1], q[1])
    assert policy.required_cameras == tuple(images)
    obs = {"joint_position": q.copy(), "images": images}
    step = policy.prepare(obs)
    assert step.skill == "place" and step.tick == 0
    np.testing.assert_array_equal(step.window[:, 28:40], 0)
    policy.act(obs, -issued)
    np.testing.assert_array_equal(policy.last_action, -issued)
    assert detector.calls == 4
