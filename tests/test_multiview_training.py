"""Contracts that must agree across recorded demonstrations, online SAC and deployment."""
import subprocess
import sys

import numpy as np
import pytest

from embodied_project.data.trajectory import Trajectory
from embodied_project.policy import policies
from embodied_project.training.registry import configure


def test_plugins_are_visible_without_training_or_rendering_imports():
    code = """
import sys
from embodied_project.policy import policies
from embodied_project.training.registry import trainers
assert policies()['multiview_gru'].on_demand
assert trainers()['multiview_imitation'].inputs == ('dataset',)
assert trainers()['multiview_sac'].inputs == ('environment',)
assert not {'torch', 'torchvision', 'sapien', 'gymnasium'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    for task in ("lift", "stack", "sort"):
        config, _ = configure({"trainer": "multiview_sac", "task": task})
        assert config["parameters"]["action_noise_std_rad"] == 0.003
    with pytest.raises(ValueError, match="artifact"):
        policies()["multiview_gru"].configure("lift", {})


@pytest.mark.parametrize(("task", "width"), [("lift", 6), ("stack", 6), ("sort", 12)])
def test_actions_round_trip_and_preserve_inactive_arm(task, width):
    from embodied_project.strategies.multiview.contract import Contract
    spec = Contract.nominal(task)
    measured = np.zeros((2, 6), np.float32)
    measured[:, -1] = 0.3
    action = np.linspace(-0.8, 0.8, width, dtype=np.float32)
    target = spec.absolute(measured, action)
    assert spec.actions == width
    np.testing.assert_allclose(spec.label(spec.active(measured), spec.active(target)), action, atol=1e-6)
    if width == 6:
        np.testing.assert_equal(measured[0], target[0])
    measured[spec.rows] = spec.upper
    np.testing.assert_allclose(spec.absolute(measured, np.ones(width))[spec.rows], measured[spec.rows], atol=1e-6)


def test_windows_align_views_actions_and_previous_command_without_future_frames():
    from embodied_project.data.adapters import JointCalibration
    from embodied_project.strategies.multiview.contract import Contract
    from embodied_project.strategies.multiview.demonstrations import read_episode
    contract = Contract.nominal("lift")

    class Clip:
        unit = "rad"
        missing = None

        def read_episode(self, episode_id):
            targets = np.zeros((6, 6), np.float32)
            targets[:, 0] = np.arange(6) / 100
            return Trajectory({"task": "lift", "joints": contract.layout.joint_fields, "unit": self.unit},
                              np.arange(7) / 30, np.zeros((7, 6), np.float32), targets)

        def synchronized_frames(self, episode_id, cameras):
            for i in range(7):
                if i != self.missing:
                    yield i, {c: np.full((3, 4, 3), i + j * 10, np.uint8) for j, c in enumerate(cameras)}

    dataset = Clip()
    episode = read_episode(dataset, 0, contract)
    np.testing.assert_equal(episode.images[:, 0, 0, 0, 0], [0, 1, 3, 4])
    np.testing.assert_equal(episode.images[:, 1, 0, 0, 0], [10, 11, 13, 14])
    np.testing.assert_equal(episode.proprio[0, 6:12], np.zeros(6))
    np.testing.assert_equal(episode.proprio[1:, 6:12], episode.actions[:-1])
    images, _, targets = episode.windows([0, 2], 4)
    np.testing.assert_equal(images[1, :, 0, 0, 0, 0], [0, 0, 1, 3])
    np.testing.assert_equal(targets[1], episode.actions[2])
    dataset.unit = "EAI .pos"
    with pytest.raises(ValueError, match="calibration"):
        read_episode(dataset, 0, contract)
    calibration = JointCalibration((1,) * 6, (0,) * 6)
    np.testing.assert_equal(read_episode(dataset, 0, contract, calibration).actions, episode.actions)
    dataset.missing = 3
    with pytest.raises(ValueError, match="frame 3"):
        read_episode(dataset, 0, contract, calibration)


def test_sac_bootstraps_at_time_limit_and_replay_keeps_episode_history():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from embodied_project.strategies.multiview.contract import history_window
    from embodied_project.strategies.multiview.feedback import Frame
    from embodied_project.strategies.multiview.sac import ReplayBuffer, Transition, bellman_target
    rewards = torch.tensor([1., 1.])
    result = bellman_target(rewards, torch.tensor([1., 0.]), 0.5, (rewards * 4, rewards * 6), 0., rewards)
    torch.testing.assert_close(result, torch.tensor([1., 3.]))
    buffer = ReplayBuffer(1)
    for episode in (1, 9):
        frame = Frame(torch.tensor([episode]), torch.tensor([0.]))
        window = history_window([frame], 3)
        state = np.zeros(2, np.float32)
        buffer.add(Transition(window, window, state, state, state, 0., False))
    windows, following, *_ = buffer.sample(np.random.default_rng(1), 2, "cpu")
    assert (windows[0] == 9).all() and (following[0] == 9).all()


def test_sac_enables_recurrent_training_and_keeps_replayed_features_frozen():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from embodied_project.strategies.multiview.contract import Contract
    from embodied_project.strategies.multiview.model import Actor
    from embodied_project.strategies.multiview.sac import Learner

    actor = Actor(Contract.nominal("lift")).eval()
    recipe, _ = configure({"trainer": "multiview_sac", "task": "lift"})
    Learner(actor, state_size=3, options=recipe["parameters"])

    assert actor.memory.training
    assert not actor.backbone.training
    assert all(not param.requires_grad for param in actor.backbone.parameters())
