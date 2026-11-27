import numpy as np
import pytest
import torch

from embodied_project.strategies.neural_contact import local_policy as local
from embodied_project.strategies.neural_contact import model as full


class Planner:
    required_cameras = ()

    def reset(self):
        self.phase = self.tick = self.calls = 0
        self.command = np.zeros((2, 6), np.float64)
        self.diagnostics = {}

    @property
    def motion_phase(self):
        return ("right", self.phase, self.tick, 2)

    def __call__(self, obs):
        self.calls += 1
        self.target = np.full(6, .4)
        self.command[1] += .004
        self.tick += 1
        if self.tick == 2:
            self.tick = 0
            self.phase += 1
        return self.command  # Intentionally aliases the planner's private state.


class Detector:
    def measure(self, rgb):
        assert rgb.shape == (2, 3, 96, 128)
        return np.zeros((2, 2, 7), dtype=np.float32)


@pytest.mark.parametrize("correct", [False, True])
def test_local_control_preserves_nominal_clock_state_and_programmed_stages(correct):
    raw = np.full(6, .5, dtype=np.float32) if correct else np.zeros(6, dtype=np.float32)
    baseline = Planner()
    baseline.reset()
    local_planner = Planner()
    policy = local.LocalPolicy(local_planner, Detector(), None, "stack")
    policy.override = lambda decision: raw
    images = {s:np.zeros((96,128,3), np.uint8) for s in ("front","right_wrist")}
    for step in range(16):
        current_phase = step // 2
        is_local = current_phase in local.PHASES
        cameras = policy.required_cameras
        assert cameras == (("front","right_wrist") if is_local and step % 2 == 0 else ())
        obs = dict(joint_position=np.zeros((2,6)), images={n:images[n] for n in cameras})
        expected = baseline(obs).copy()
        decision = policy.prepare(obs)
        assert policy.prepare(obs) is decision
        if is_local:
            assert decision.phase == current_phase
            np.testing.assert_array_equal(decision.nominal, expected[1])
            assert decision.window[-1, 40 + local.PHASES.index(current_phase)] == 1
        else:
            assert decision is None
        actual = policy.act(obs)
        np.testing.assert_array_equal(local_planner.command, expected)
        assert local_planner.calls == baseline.calls == step + 1
        if is_local and correct:
            expected[1] = local.decode_action(expected[1], raw)
        np.testing.assert_array_equal(actual, expected)


def test_local_actor_starts_at_zero_and_old_action_formats_are_rejected(tmp_path):
    actor = local.LocalActor()
    with torch.inference_mode():
        action = actor(torch.ones((2,4,48)))
    assert torch.count_nonzero(action) == 0
    kwargs = dict(task="lift", vision="vision.pt", vision_sha256="pinned", stage="bc")
    path = local.save_actor(tmp_path/"local.pt", actor, **kwargs)
    old = full.save_actor(tmp_path/"full.pt", full.ContactActor(), **kwargs)
    _, meta = local.load_actor(path,task="lift")
    assert meta["format"] == meta["action_contract"] == local.FORMAT
    with pytest.raises(ValueError,match="mismatch"):
        local.load_actor(old)
    with pytest.raises(ValueError,match="mismatch"):
        full.load_actor(path)
