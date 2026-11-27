from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from embodied_project.strategies.metric_contact import stack_alignment_data as labels
from embodied_project.strategies.metric_contact import stack_alignment_fit as fit
from embodied_project.strategies.metric_contact import stack_alignment_vision as align
from embodied_project.strategies.metric_contact.gripper_geometry import attachment_in_gripper
from embodied_project.strategies.metric_contact.vision import EncodedView
from embodied_project.strategies.tabletop.geometry import kinematics


class FrozenSensor:
    task, colors, legacy_lift = "stack", ("red", "green"), False
    checkpoint_sha256, bundle_sha256, device = "e"*64, "b"*64, "cpu"
    split_seeds = {"training": [1], "validation": [2]}

    def __init__(self, root=Path(".")):
        self.root, self.encodes = root, 0

    def encode_views(self, images):
        self.encodes += 1
        n = len(images)
        stats = torch.zeros(n, 2, 7)
        stats[:, :, 0] = torch.tensor(np.asarray(images)[:, 0, 0, :2].copy(), dtype=torch.float32)/255
        return EncodedView(torch.zeros(n, 195, 6, 8, dtype=torch.float16),
                           torch.zeros(n, 2, 6, 8, dtype=torch.float16), stats)

    def front_encoded(self, f, colors):
        return {c: torch.tensor([.21, -.18]).expand(len(f.context), 2).clone() for c in colors}

    def wrist_encoded(self, f, q, arm):
        positions = {"red": [.014, .006, .034], "green": [.002, -.004, .012]}
        return {c: (torch.tensor(positions[c]).expand(len(q), 3).clone(), f.moments[:, i, 0])
                for i, c in enumerate(self.colors)}


def test_native_direction_once_per_view_and_occluded_attachment():
    sensor = FrozenSensor()
    observer = align.StackAlignmentObserver(sensor)
    q = np.array([0., -.2, .3, .2, -.1, .2], np.float32)
    image = np.full((96, 128, 3), 255, np.uint8)
    first = observer.observe(image, image, q, 3, 0, step=45)
    r, g = first.metrics["red"][1], first.metrics["green"][1]
    delta = kinematics("right").gripper(q)[:3, :3] @ (r-g)
    np.testing.assert_allclose(first.delta_xy_m, delta[:2], atol=1e-8)
    assert first.gap_m == pytest.approx(delta[2]-.03)
    assert first.source == "two_wrists" and sensor.encodes == 2
    assert first.attachment_valid and first.attachment_age == 0
    np.testing.assert_allclose(first.attachment_local_m, attachment_in_gripper(r, q[5]))
    hidden_red = image.copy()
    hidden_red[:, :, 0] = 0
    second = observer.observe(image, hidden_red, q, 6, 1, step=62)
    assert second.source == "attachment_green_wrist" and second.attachment_age == 17
    np.testing.assert_allclose(second.delta_xy_m, first.delta_xy_m, atol=1e-8)
    assert second.as_array().shape == (12,) and observer.latest_metrics is second.metrics
    observer.reset()
    unobserved = observer.observe(image, hidden_red, q, 6, 1)
    assert not unobserved.attachment_valid and unobserved.attachment_age == -1


def test_surface_gap_accounts_for_tilt_and_fits_use_reserved_sets(tmp_path):
    class Cube:
        def __init__(self, p):
            self.matrix = np.eye(4)
            self.matrix[:3, 3] = p
        def get_pose(self):
            return SimpleNamespace(to_transformation_matrix=lambda: self.matrix)
    r, g = Cube([.004, .001, .047]), Cube([0., 0., .015])
    sim = SimpleNamespace(red_cube=r, green_cube=g, task_config=SimpleNamespace(cube_half_size_m=.015))
    aligned, ready = labels.geometry_labels(sim)
    np.testing.assert_allclose(aligned, [.004, .001, .002], atol=1e-7)
    assert ready
    angle = np.pi/4
    r.matrix[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    tilted, ready = labels.geometry_labels(sim)
    assert tilted[2] < -.003 and not ready
    assert .0055 == align.READY_XY_M == labels.READY_XY_M and .003 == align.READY_GAP_M == labels.READY_GAP_M
    for split, s in (("training", 51), ("validation", 52)):
        recorder = labels.AlignmentRecorder(s, split)
        recorder.save(tmp_path/split/f"{s}.npz", success=False)
    _, sets = fit.audit(tmp_path, {"training": [1], "validation": [2]}, set())
    assert sets == {"training": [51], "validation": [52]}
    with pytest.raises(ValueError, match="independent"):
        fit.audit(tmp_path, {"training": [], "validation": []}, {51})


@torch.inference_mode()
def test_frozen_alignment_head_preserves_zero_residual_and_rejects_wrong_base(tmp_path):
    sensor = FrozenSensor(tmp_path)
    observer = align.StackAlignmentObserver(sensor)
    image = np.ones((2, 96, 128, 3), np.uint8)*255
    q = np.zeros((2, 6), np.float32)
    features, raw = observer.prepare_batch(image, image, q, [3, 6], [0, 0], [1, 2])
    head = align.AlignmentHead()
    xyz, _ = head(features)
    np.testing.assert_array_equal(xyz.numpy(), features.base.numpy())
    fit.save(tmp_path/"fine.pt", head, sensor, {"training": [51], "validation": [52]}, 1, .5)
    frozen = align.StackAlignmentObserver(sensor, "fine.pt")
    assert not any(p.requires_grad for p in frozen.head.parameters())
    before = frozen.observe(image[0], image[0], q[0], 3, 0)
    output = frozen.observe(image[1], image[1], q[1], 6, 0)
    np.testing.assert_allclose(output.delta_xy_m, raw[1].delta_xy_m, atol=1e-8)
    assert before.learned and 0 <= output.ready_prob <= 1
    sensor.checkpoint_sha256 = "a"*64
    with pytest.raises(ValueError, match="SHA256"):
        align.StackAlignmentObserver(sensor, "fine.pt")
