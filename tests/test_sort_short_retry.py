"""Sort's second pickup, measured-jaw geometry and no empty transit, without physics."""
from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.conventions import ARM_INDEX
from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
from embodied_project.strategies.tabletop import policy as tabletop
from embodied_project.strategies.tabletop.residual import Residual


class PoseStream:
    cameras = ("front",)

    def __init__(self):
        self.queries = []
        self.reject = False

    def estimate(self, obs, colors, diagnostics):
        color, = colors
        self.queries.append((color, obs["images"]["front"]))
        if self.reject:
            raise ValueError("no fresh target")
        return {color: SimpleNamespace(xy_m=np.array([.22+.002*len(self.queries), -.015]), yaw_rad=0.)}


class CartesianArm:
    """A directly actuated test wrist whose first three joints are wrist XYZ."""

    limits = np.tile([[-np.pi], [np.pi]], (1, 6))

    def __init__(self, arm):
        self.y = -.18 if arm == "right" else .18

    def grasp(self, xyz, heading, opening, seed, tool):
        return np.r_[np.asarray(xyz)-np.array([0., self.y, 0.])-tool, 0., 0., opening]

    def gripper(self, q):
        pose = np.eye(4)
        pose[:3, 3] = q[:3] + [0., self.y, 0.]
        return pose


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(tabletop, "kinematics", CartesianArm)
    planner = tabletop.PickPlacePolicy("sort", Residual(), PoseStream())
    planner.fast_handoff = True
    q = np.zeros((2, 6))
    clock = 0

    def step(count=1):
        nonlocal q, clock
        for _ in range(count):
            images = {camera: clock for camera in planner.required_cameras}
            q = planner({"joint_position": q, "images": images})
            clock += 1
        return q.copy()

    return planner, step


def test_short_retry_reacquires_then_centers_each_pad_pair_without_moving_other_arm(run):
    p, step = run
    first = step(79)
    assert p.motion_phase == ("right", 3, 13, 26)
    assert p.handle_grasp_miss("left") == "ignored"
    assert p.handle_grasp_miss("right", 317) == "retry"
    assert p.handle_grasp_miss("right") == "ignored"
    assert p.diagnostics["sort_grasp_misses"][0]["required_retry_steps"] == 303
    for tick in range(6):
        assert p.motion_phase == ("right", 9, tick, 6) and not p.required_cameras
        q = step()
        assert p.sort_recovery_command
        np.testing.assert_array_equal(q[ARM_INDEX["left"]], first[ARM_INDEX["left"]])
    assert q[ARM_INDEX["right"], 5] == 1. and p.required_cameras == ("front",)
    step(4)
    assert p.estimator.queries == [("red", 0), ("red", 85)]
    assert p.motion_phase == ("right", 1, 0, 12) and not p.sort_recovery_command
    q = step(12)[ARM_INDEX["right"]]
    assert p.motion_phase == ("right", 2, 0, 12) and q[5] == tabletop.SORT_RETRY_APPROACH_RAD
    fk = CartesianArm("right")
    center = fk.gripper(q)[:3, 3] + pad_midpoint_in_gripper(q[5])
    np.testing.assert_allclose(center, [.224, -.015, .020], atol=1e-8)
    for _ in range(12):
        q = step()[ARM_INDEX["right"]]
        actual_center = fk.gripper(q)[:3, 3] + pad_midpoint_in_gripper(max(q[5], tabletop.SORT_CUBE_WIDTH_RAD))
        np.testing.assert_allclose(actual_center, center, atol=.003)
    assert p.motion_phase == ("right", 3, 0, 13)
    q = step(13)
    assert p.motion_phase == ("right", 4, 0, 28)
    np.testing.assert_array_equal(q[ARM_INDEX["left"]], first[ARM_INDEX["left"]])
    assert p.sort_grasp_attempts == {"right": 1, "left": 0}


@pytest.mark.parametrize(("fast", "remaining", "branch"), [
    (True, 317, "retry"), (True, 302, "skip_arm"), (False, 317, "skip_arm"),
    (True, 196, "skip_arm"), (True, 195, "finish")])
def test_budget_reserves_safe_clearance_and_other_objects_release(run, fast, remaining, branch):
    p, step = run
    p.fast_handoff = fast
    step(79)
    assert p.handle_grasp_miss("right", remaining) == branch
    if branch == "skip_arm":
        original_left = p.command[ARM_INDEX["left"]].copy()
        step(6)
        assert p.motion_phase == ("right", 8, 0, 21)
        np.testing.assert_array_equal(step(21)[ARM_INDEX["left"]], original_left)
        assert p.required_cameras == ("front",)
        step()
        assert p.estimator.queries[-1] == ("green", 106)
    elif branch == "finish":
        step(6)
        assert p.finished and p.motion_phase is None


def test_second_miss_leaves_only_active_arm_and_left_can_also_retry(run):
    p, step = run
    step(79)
    assert p.handle_grasp_miss("right") == "retry"
    step(41)
    assert p.motion_phase == ("right", 3, 7, 13)
    assert p.handle_grasp_miss("right") == "skip_arm"
    step(6+21)
    assert p.required_cameras == ("front",)
    step(24+22+20+10)
    assert p.motion_phase == ("left", 3, 10, 26)
    other = p.command[ARM_INDEX["right"]].copy()
    assert p.handle_grasp_miss("left") == "retry"
    step(41)
    assert p.handle_grasp_miss("left") == "finish"
    q = step(6)
    np.testing.assert_array_equal(q[ARM_INDEX["right"]], other)
    assert p.finished and p.motion_phase is None
    assert [v["outcome"] for v in p.diagnostics["sort_grasp_misses"]] == ["retry", "skip_arm", "retry", "finish"]
    assert [color for color, _ in p.estimator.queries] == ["red", "red", "green", "green"]


def test_failed_retry_localization_opens_and_parks_without_stale_target(run):
    p, step = run
    step(79)
    assert p.handle_grasp_miss("right") == "retry"
    step(6)
    p.estimator.reject = True
    step()
    assert p.sort_recovery_command and p.motion_phase == ("right", 9, 1, 6)
    assert p.diagnostics["sort_retry_rejections"][-1]["outcome"] == "skip_arm"
    step(5+21)
    p.estimator.reject = False
    step()
    assert p.estimator.queries[-1] == ("green", 112)


@pytest.mark.parametrize(("arm", "xy", "measured"), [
    ("right", [.27238756, .02575433], [-.7574772, .5457593, -.7705044, 1.4520099, -.7115938, .8614086]),
    ("left", [.21888909, -.00016018], [.7854409, .1808992, -.3031628, 1.5908054, .3207275, .8668914])])
def test_archived_retry_reaches_within_urdf_limits_and_preserves_center_during_closure(arm, xy, measured):
    # Front RGB predictions and measured retry-entry postures from baseline 67100000.
    color = "red" if arm == "right" else "green"
    sensor = SimpleNamespace(cameras=(), estimate=lambda *_: {color: SimpleNamespace(xy_m=np.array(xy), yaw_rad=0.)})
    p = tabletop.PickPlacePolicy("sort", Residual(), sensor)
    p.adapt_hover, p._short_pick, p.leg = True, arm, int(arm == "left")
    q = np.zeros((2, 6))
    row = ARM_INDEX[arm]
    q[row] = measured
    model = tabletop.kinematics(arm)
    center = np.r_[xy, .020]
    for _ in range(sum(tabletop.SORT_RETRY_PICK_TICKS)):
        phase = p.motion_phase
        q = p({"joint_position": q})
        assert np.all((model.limits[0] <= q[row]) & (q[row] <= model.limits[1]))
        if phase and phase[1] == 2:
            posture = model.gripper(q[row])
            middle = pad_midpoint_in_gripper(max(q[row, 5], tabletop.SORT_CUBE_WIDTH_RAD))
            assert np.linalg.norm(posture[:3, 3] + posture[:3, :3] @ middle - center) < .003
    assert p.motion_phase[:2] == (arm, 4)
