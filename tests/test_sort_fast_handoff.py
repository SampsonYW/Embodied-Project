"""Pure controller clock, command continuity and camera ownership for Sort."""
from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.conventions import ARM_INDEX
import embodied_project.controllers.tabletop.planner as tabletop
from embodied_project.controllers.tabletop.parameters import Residual


LEFT, RIGHT = ARM_INDEX["left"], ARM_INDEX["right"]


class Estimator:
    cameras = ("front",)

    def __init__(self, unclear=None):
        self.queries = []
        self.unclear = unclear

    def estimate(self, observation, objects, diagnostics):
        color, = objects
        frame = observation["images"]["front"]
        self.queries.append((color, frame))
        if color == "green":
            if self.unclear == "missing" and frame == 179:
                raise ValueError("green unavailable")
            diagnostics["green_heading_fallback"] = self.unclear == "partial" and frame == 179
        return {color: SimpleNamespace(xy_m=np.array([.223, .02 if color == "green" else -.02]), yaw_rad=0.)}


class TestKinematics:
    __test__ = False

    def __init__(self, arm, crosses_center):
        self.arm = arm
        self.crosses_center = crosses_center
        self.base_y = -.18 if arm == "right" else .18

    def grasp(self, xyz, heading, opening, seed, tool):
        return np.array([xyz[0], xyz[1] - self.base_y, xyz[2], .2, -.1, opening])

    def gripper(self, q):
        pose = np.eye(4)
        pose[:3, 3] = [q[0], self.base_y + q[1], q[2]]
        pose[:3, 3] -= tabletop.TOOLS["sort"][0]
        if self.crosses_center and self.arm == "right" and .08 < q[0] < .14:
            pose[1, 3] += .2
        return pose


def controller(monkeypatch, *, fast=None, unclear=None, crosses_center=False):
    monkeypatch.setattr(tabletop, "kinematics", lambda arm: TestKinematics(arm, crosses_center))
    planner = tabletop.PickPlacePolicy("sort", Residual(), Estimator(unclear))
    if fast is not None:
        planner.fast_handoff = fast
    return planner


def drive(planner, steps, start=0, q=None, at_tick=None):
    q = np.zeros((2, 6)) if q is None else q.copy()
    commands = []
    for tick in range(start, start + steps):
        if at_tick is not None:
            at_tick(tick, q)
        cameras = planner.required_cameras
        obs = {"joint_position": q, "images": {name: tick for name in cameras}}
        q = planner(obs)
        commands.append(q.copy())
    return np.asarray(commands)


def test_overlap_preserves_each_trajectory_and_queries_left_21_ticks_sooner(monkeypatch):
    serial = controller(monkeypatch)
    before = drive(serial, 379)
    fast = controller(monkeypatch, fast=True)
    after = drive(fast, 358)
    assert serial.finished and fast.finished
    assert serial.estimator.queries == [("red", 0), ("green", 200)]
    assert fast.estimator.queries == [("red", 0), ("green", 179)]
    assert "sort_handoff" not in serial.diagnostics
    assert (fast.diagnostics["sort_handoff"], fast.diagnostics["sort_handoff_saved_steps"]) == ("parallel_home", 21)
    np.testing.assert_array_equal(after[:179], before[:179])
    # No jump to home and no overwrite of a concurrent left command.
    np.testing.assert_array_equal(after[179:200, RIGHT], before[179:200, RIGHT])
    np.testing.assert_array_equal(after[179:, LEFT], before[200:, LEFT])
    assert np.any(after[179, LEFT] != after[178, LEFT])
    assert np.any(after[179, RIGHT] != after[199, RIGHT])
    np.testing.assert_array_equal(after[200:, RIGHT], np.broadcast_to(before[200, RIGHT], after[200:, RIGHT].shape))
    fast.reset()
    assert fast.fast_handoff and fast.required_cameras == ("front",)


@pytest.mark.parametrize("guard", ["jaw", "low", "out_of_cell", "swept_path"])
def test_failed_measured_clearance_retains_serial_camera_and_left_commands(monkeypatch, guard):
    planner = controller(monkeypatch, fast=True, crosses_center=guard == "swept_path")
    def measured(tick, q):
        if tick == 178:
            if guard == "jaw":
                q[RIGHT, -1] = .1
            elif guard == "low":
                q[RIGHT, 2] = .035
            elif guard == "out_of_cell":
                q[RIGHT, 1] = .15
    commands = drive(planner, 202, at_tick=measured)
    assert planner.estimator.queries == [("red", 0), ("green", 200)]
    assert planner.diagnostics["sort_handoff_saved_steps"] == 0
    np.testing.assert_array_equal(commands[179:200, LEFT], np.zeros((21, 6)))


@pytest.mark.parametrize("unclear", ["missing", "partial"])
def test_early_view_fallback_reacquires_after_parking(monkeypatch, unclear):
    plan = controller(monkeypatch, fast=True, unclear=unclear)
    commands = drive(plan, 202)
    assert plan.estimator.queries == [("red", 0), ("green", 179), ("green", 200)]
    assert plan.diagnostics["sort_handoff"] == "serial_reobserve"
    assert plan.diagnostics["sort_handoff_saved_steps"] == 0
    assert not plan.finished and "rejection" not in plan.diagnostics
    np.testing.assert_array_equal(commands[179:200, LEFT], np.zeros((21, 6)))


@pytest.mark.parametrize("arm", ["left", "right"])
def test_retry_during_overlap_preserves_other_arm_and_fresh_query(monkeypatch, arm):
    plan = controller(monkeypatch, fast=True)
    commands = drive(plan, 183)
    plan.retry_grasp(arm)
    after = drive(plan, 21, 183, commands[-1])
    if arm == "left":
        assert plan.estimator.queries[-1] == ("green", 200)
        np.testing.assert_array_equal(after[:17, LEFT], np.tile(commands[-1, LEFT], (17, 1)))
        np.testing.assert_allclose(after[16, RIGHT], [0, 0, 0, 0, 0, 1])
    else:
        assert plan.estimator.queries[-1] == ("red", 183)
        np.testing.assert_array_equal(after[:, LEFT], np.tile(commands[-1, LEFT], (21, 1)))
        assert not np.allclose(after[16, RIGHT], [0, 0, 0, 0, 0, 1])
