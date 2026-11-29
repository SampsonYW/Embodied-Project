import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import embodied_project.perception.wrist.lift as legacy
from embodied_project.controllers.gripper_geometry import PAD_POINTS, attachment_in_gripper, jaw_joint, pad_midpoint_in_gripper
from embodied_project.perception.wrist.sensor import MetricSensor, TaskVision, save_checkpoint, write_bundle
from embodied_project.training.vision.fit_wrist import working_masks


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
