import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from embodied_project.strategies.grasp_vision import model as legacy
from embodied_project.strategies.metric_contact.gripper_geometry import (
    PAD_POINTS, attachment_in_gripper, jaw_joint, pad_midpoint_in_gripper,
)
from embodied_project.strategies.metric_contact.vision import MetricSensor, TaskVision, save_checkpoint, write_bundle
from embodied_project.strategies.metric_contact import vision_evaluate
from embodied_project.strategies.metric_contact.vision_evaluate import blind_inventory, wrist_donors
from embodied_project.strategies.metric_contact.vision_fit import working_masks


@pytest.fixture
def inputs():
    rng = np.random.default_rng(3901)
    front = rng.integers(0, 256, (1, 96, 128, 3), dtype=np.uint8)
    wrist = rng.integers(0, 256, front.shape, dtype=np.uint8)
    q = rng.uniform(-.7, .7, (1, 6)).astype(np.float32)
    return front, wrist, q


def nchw(array):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(0, 3, 1, 2)))


def test_published_lift_contract_and_digest(tmp_path, inputs):
    model = legacy.GraspVision().eval()
    src = tmp_path / "existing-lift.pt"
    legacy.save_model(model, src, split_seeds={"training": [100], "validation": [101]},
                      detector_sha256="a" * 64, epoch=2, selection_score_mm=10.)
    bundle = tmp_path / "bundle.json"
    write_bundle(tmp_path, src, bundle)
    sensor = MetricSensor(tmp_path, "bundle.json")
    front, wrist, q = inputs
    result = sensor.measure_batch(front, wrist, q, "right")["red"]
    expected = model.predict(nchw(front), nchw(wrist), torch.from_numpy(q))
    for found, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(found, target.numpy())
    initial = sensor.estimate_xy(front[0], ("red",))
    np.testing.assert_array_equal(initial["red"], result[0][0])
    assert sensor.split_seeds["validation"] == [101]
    spec = json.loads(bundle.read_text())
    spec["checkpoint"]["sha256"] = "0" * 64
    bundle.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="SHA256"):
        MetricSensor(tmp_path, bundle)


@torch.inference_mode()
def test_native_two_color_logits_and_swap_free_sort_routing(tmp_path, inputs):
    model = TaskVision("sort").eval()
    front, wrist, q = inputs
    image = nchw(front)
    features = model.encode_rgb(image)
    canon = model.detector(image).softmax(1)
    expected = torch.nn.functional.adaptive_avg_pool2d(canon[:, 1:3], (6, 8)).half()
    torch.testing.assert_close(features.masks, expected, rtol=0, atol=0)
    path = tmp_path / "sort.pt"
    save_checkpoint(path, model, detector_sha256="b" * 64, split_seeds={"training": [1], "validation": [2]},
                    epoch=1, validation={"score_mm": 10.})
    bundle = tmp_path / "sort.json"
    write_bundle(tmp_path, path, bundle)
    sensor = MetricSensor(tmp_path, bundle)
    xy = sensor.estimate_xy(front[0], ("green", "red"))
    assert set(xy) == {"red", "green"}
    for arm, color in (("left", "green"), ("right", "red")):
        measured = sensor.measure(front[0], wrist[0], q[0], arm)
        assert set(measured) == {color}
        position, relative, probability = measured[color]
        np.testing.assert_array_equal(position, xy[color])
        assert relative.shape == (3,) and 0. <= probability <= 1.


def test_active_arm_and_support_placement_strata():
    data = SimpleNamespace(task="sort", meta={"phase": np.array([1, 2, 5, 6]),
                                              "active_arm": np.array([0, 1, 0, 1])})
    pick, place, relevant = working_masks(data, "left", "green")
    np.testing.assert_array_equal(pick, [1, 0, 0, 0])
    np.testing.assert_array_equal(place, [0, 0, 1, 0])
    np.testing.assert_array_equal(relevant, [1, 0, 1, 0])
    data.task = "stack"
    _, _, relevant = working_masks(data, "right", "green")
    np.testing.assert_array_equal(relevant, [0, 0, 0, 1])


def test_blind_provenance_and_wrist_donor_matching(tmp_path):
    blind = tmp_path / "blind"
    blind.mkdir()
    np.savez(blind / "sample.npz", split="blind", seed=np.array([11, 11]))
    with pytest.raises(ValueError, match="Previously used"):
        blind_inventory(tmp_path, {11})
    shards, _ = blind_inventory(tmp_path, {22})
    assert shards[0].seeds == {11}
    meta = {"seed": np.array([1, 2, 2, 3, 4]), "phase": np.array([5, 5, 5, 5, 5]),
            "phase_tick": np.array([3, 3, 3, 6, 3]), "active_arm": np.ones(5),
            "strength": np.ones(5)}
    visible = np.array([1, 1, 1, 1, 0], bool)
    donors = wrist_donors(meta, np.ones(5, bool), visible, np.random.default_rng(123))
    valid = donors >= 0
    np.testing.assert_array_equal(valid, [1, 1, 1, 0, 0])
    assert np.all(meta["seed"][valid] != meta["seed"][donors[valid]])


def test_attachment_uses_measured_jaw_frame():
    angles = np.array([-.1, .12, .7])
    xyz, origin, axis = jaw_joint()
    fixed = np.array(PAD_POINTS["gripper_link"][:3])
    moving = np.array(PAD_POINTS["moving_jaw_so101_v1_link"][:3])
    expected = np.stack([.5*(fixed + xyz + origin @ cv2.Rodrigues(axis * q)[0] @ moving) for q in angles])
    np.testing.assert_allclose(pad_midpoint_in_gripper(angles), expected, atol=1e-12)
    constant_attachment = np.tile([.01, .02, -.09], (3, 1))
    np.testing.assert_allclose(attachment_in_gripper(constant_attachment - expected, angles), constant_attachment)
    assert np.linalg.norm(expected[2] - expected[0]) > .005


def test_blind_entry_exercises_stack_pair_and_attachment_without_physics(tmp_path, monkeypatch):
    class Sensor:
        task, colors, arms, device = "stack", ("red", "green"), ("right",), "cpu"
        bundle_sha256 = checkpoint_sha256 = outline_sha256 = "0" * 64
        split_seeds = {"training": [1], "validation": [2]}

        def __init__(self, *args):
            pass

        def encode_views(self, image):
            value = torch.as_tensor(image[:, 0, 0, :].copy(), dtype=torch.float32) / 255.
            return legacy.ViewFeatures(value, value)

        def front_encoded(self, f, colors):
            return {c: f.context[:, :2] for c in colors}

        def wrist_encoded(self, f, q, arm):
            return {c: (f.context, torch.ones(len(q))) for c in self.colors}

        def measure_batch(self, front, wrist, q, arm):
            xy = self.front_encoded(self.encode_views(front), self.colors)
            return {c: (xy[c].numpy(), v.numpy(), p.numpy()) for c, (v, p) in
                    self.wrist_encoded(self.encode_views(wrist), q, arm).items()}

    root = tmp_path / "data" / "blind"
    root.mkdir(parents=True)
    for seed in (10, 22):
        n = 4
        pixels = np.full((n, 3, 96, 128), seed, np.uint8)
        q = np.zeros((n, 1, 6), np.float32)
        np.savez(root / f"scene-{seed}.npz", format="metric_contact_rgb_supervision_v1", split="blind",
                 task="stack", arms=["right"], colors=["red", "green"], seed=np.full(n, seed),
                 front=pixels, wrist=pixels[:, None], q=q, front_xy=np.full((n, 2, 2), seed/255, np.float32),
                 wrist_rel=np.full((n, 1, 2, 3), seed/255, np.float32), visible=np.ones((n, 1, 2), np.uint8),
                 front_visible=np.ones((n, 2), np.uint8), strength=np.ones(n), phase=np.array([-1, 3, 5, 6]),
                 active_arm=np.array([-1, 1, 1, 1]), planner_query=np.array([1, 0, 0, 0]),
                 step=np.arange(n), phase_tick=np.zeros(n), contacts=np.full((n, 1, 2), 2),
                 cube_bottom_m=np.full((n, 2), .08), episode_success=np.array(1))
    monkeypatch.setattr(vision_evaluate, "MetricSensor", Sensor)
    result = vision_evaluate.run(SimpleNamespace(root=tmp_path, data="data", bundle="bundle.json",
                                 output="report", batch_size=3, device="cpu", shuffle_seed=32))
    assert result["scenes"] == 2
    assert result["primary"]["right/red"]["visible"]["median_mm"] < 1e-5
    assert result["wrist_shuffle"]["right/green"]["groups"]["place_visible"]["mean_paired_change_mm"] > 5
    stack = result["strong_stack_placement"]
    assert stack["groups"]["both_visible"]["fraction_of_estimates_within_6mm"] == 1
    assert stack["red_attachment"]["groups"]["bilateral_red_now"]["anchor_coverage_frames"] == 4
