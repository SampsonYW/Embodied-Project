"""Interfaces shared by real demonstrations, physics workers and the RGB evaluation policy."""
import subprocess
import sys

import numpy as np
import pytest


def test_plugin_discovery_is_lightweight_and_sac_requires_imitation():
    code = """
import sys
from embodied_project.policy import policies
from embodied_project.training.registry import trainers
assert policies()['object_gru'].on_demand
assert all(t in trainers() for t in ('object_vision', 'object_imitation', 'object_sac'))
assert not {'torch', 'torchvision', 'sapien', 'gymnasium'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    from embodied_project.training.registry import configure
    with pytest.raises(ValueError, match="initial_actor"):
        configure({"trainer": "object_sac", "task": "sort"})


def test_mask_geometry_and_missing_slots():
    pytest.importorskip("cv2")
    from embodied_project.strategies.structured.geometry import describe
    labels = np.zeros((21, 41), np.uint8)
    labels[8:13, 18:23] = 1
    slots = describe(labels, np.full(labels.shape, 0.75))
    np.testing.assert_allclose(slots[0], [0, 0, 5/41, 5/21, 1, 0, 0.75], atol=1e-6)
    np.testing.assert_array_equal(slots[1], 0)


def test_projection_uses_camera_axes_and_delay_is_episode_local():
    sapien = pytest.importorskip("sapien")
    from embodied_project.strategies.structured.geometry import describe
    from embodied_project.strategies.structured.projection import SensorError, silhouette
    world = np.array([[1, y, z] for y in (0.15, 0.25) for z in (-0.15, -0.05)])
    slots = describe(silhouette([(1, world)], sapien.Pose(), (100, 100, 64, 48)))[None]
    # +Y is camera-left and -Z is down. The projected center is (44,58) in a 128x96 image.
    np.testing.assert_allclose(slots[0, 0, :2], [2*44/127-1, 2*58/95-1], atol=1e-6)
    empty = np.zeros_like(slots)
    delayed = SensorError(np.random.default_rng(1), position_noise=0, dropout=0, delay=1)
    np.testing.assert_array_equal(delayed(slots), slots)
    np.testing.assert_array_equal(delayed(empty), slots)
    np.testing.assert_array_equal(delayed(empty), empty)
    omitted = SensorError(np.random.default_rng(1), position_noise=0, dropout=1, delay=0)
    np.testing.assert_array_equal(omitted(slots), empty)


def test_imitation_windows_never_cross_trajectories():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from embodied_project.strategies.control.contract import Contract
    from embodied_project.strategies.structured.imitation import batch_loss
    class Reader:
        contract = Contract.nominal("lift", history=3)
        def __call__(self, slots, proprio):
            torch.testing.assert_close(slots[:, :, 0], torch.tensor([[1., 1., 2.], [9., 9., 9.]]))
            return proprio[:, -1]
    readings = np.array([[1], [2], [9], [8]], np.float32)
    cache = (readings, readings, readings, np.array([0, 0, 2, 2]))
    assert batch_loss(Reader(), cache, np.array([1, 2]), "cpu").item() == 0.


def test_task_stage_and_detector_checkpoint_binding(tmp_path):
    pytest.importorskip("torch")
    from embodied_project.strategies.control.contract import Contract
    from embodied_project.strategies.structured.actor import ObjectActor
    from embodied_project.strategies.structured.artifacts import load_actor, save_actor
    actor = ObjectActor(Contract.nominal("sort"))
    path = tmp_path / "actor.pt"
    save_actor(actor, path, vision_sha256="a"*64, stage="imitation")
    restored, fingerprint = load_actor(path, "sort", "cpu", stage="imitation")
    assert restored.contract.actions == 12 and fingerprint == "a"*64
    with pytest.raises(ValueError, match="fingerprints"):
        load_actor(path, "sort", "cpu", vision_sha256="b"*64)
    with pytest.raises(ValueError, match="task"):
        load_actor(path, "stack", "cpu")
    save_actor(restored, path, vision_sha256=fingerprint, stage="sac", parent_sha256="c"*64)
    with pytest.raises(ValueError, match="imitation"):
        load_actor(path, "sort", "cpu", stage="imitation")


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
def test_physics_workers_reset_history_and_bootstrap_at_time_limit(task):
    pytest.importorskip("sapien")
    from embodied_project.training.registry import configure
    from embodied_project.strategies.control.contract import Contract
    from embodied_project.strategies.structured.geometry import FIELDS, OBJECTS
    from embodied_project.strategies.structured.rollouts import PhysicsWorker
    opts = configure({"task": task, "trainer": "object_sac", "parameters": {
        "initial_actor": "unused", "episode_steps": 1, "dropout": 0., "delay": 0., "position_noise": 0.}})[0]
    c = Contract.nominal(task)
    worker = PhysicsWorker(c, opts["parameters"], 42)
    try:
        first = worker.reset()
        action = np.full(c.actions, 0.25, np.float32)
        final, _, terminated, reset, _ = worker.step(action)
        assert not worker.env.unwrapped.cameras and not terminated and reset is not None
        assert first.objects.shape == (len(c.layout.cameras), len(OBJECTS), len(FIELDS))
        assert first.objects[0, 0, -1] > 0
        np.testing.assert_array_equal(final.proprio[c.actions:2*c.actions], action)
        np.testing.assert_array_equal(reset.proprio[c.actions:2*c.actions], 0)
        assert np.isfinite(final.critic).all()
    finally:
        worker.env.close()
