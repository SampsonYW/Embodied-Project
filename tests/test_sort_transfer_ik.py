"""Sort case 67100000: archived camera estimate and measured pre-lift joints, no simulator."""
from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.conventions import ARM_INDEX
from embodied_project.perception.estimators import PlanarPose
import embodied_project.controllers.tabletop.planner as tabletop
from embodied_project.controllers.tabletop.geometry import kinematics
from embodied_project.controllers.tabletop.parameters import Residual


RIGHT = ARM_INDEX["right"]
XY = [.2764253616333008, .024209216237068176]
HEADING = np.deg2rad(-37.)
MEASURED = np.array([-.6900986433029175, 1.0762677192687988, -1.2851638793945312,
                     1.5241819620132446, .2951481342315674, .22365108132362366])


def planner(active):
    sensor = SimpleNamespace(cameras=(), estimate=lambda *args: {"red": PlanarPose(np.array(XY), HEADING)})
    result = tabletop.PickPlacePolicy("sort", Residual(), sensor)
    result.adapt_hover = active
    return result


def enter_lift(active):
    plan = planner(active)
    q = np.zeros((2, 6))
    q[RIGHT, 5] = 1.
    for _ in range(66):
        q = plan({"joint_position": q})
    assert plan.motion_phase == ("right", 3, 0, 26)
    q[RIGHT] = MEASURED
    return plan, q


def test_archived_loaded_state_reaches_original_lift_and_transfer_with_the_same_limits():
    old, q = enter_lift(False)
    old({"joint_position": q})
    assert old.finished and old.diagnostics["rejection_phase"] == {"arm":"right", "phase":3, "tick":0}

    plan, q = enter_lift(True)
    model, tool = kinematics("right"), np.array(tabletop.TOOLS["sort"][1])
    for z in np.arange(.089, .0705, -.003):
        with pytest.raises(ValueError):
            model.grasp(np.r_[XY, z], HEADING, .09, MEASURED, tool)
    points = []
    for tick in range(26):
        q = plan({"joint_position": q})
        assert np.all((q[RIGHT] >= model.limits[0]) & (q[RIGHT] <= model.limits[1]))
        pose = model.gripper(q[RIGHT])
        points.append(pose[:3, 3] + pose[:3, :3] @ tool)
        if tick == 0:
            np.testing.assert_allclose(q[RIGHT], MEASURED + (plan.target - MEASURED)/(.76*26))
            assert np.max(abs(q[RIGHT] - MEASURED)) < .03
    np.testing.assert_allclose(points[-1], [*XY, .089], atol=.0004, rtol=0)
    assert np.all(np.diff(np.array(points)[:, 2]) >= -1e-6)
    assert plan.diagnostics["transit_ik_reseeds"][0]["seed"] == "previous_hover"
    assert "hover_adjustments" not in plan.diagnostics and plan.motion_phase == ("right", 4, 0, 28)
    plan({"joint_position": q})
    assert plan.motion_phase == ("right", 4, 1, 28) and "rejection" not in plan.diagnostics


def test_alternate_solution_whose_joint_path_dips_below_the_load_is_rejected():
    plan = planner(True)
    plan.arm, plan.phase, plan.heading = "right", 4, 0.
    plan.start = np.array([0., .3, 0., 0., 0., .09])
    home = np.zeros(6)
    plan._last_hover["right"] = home
    class Branches:
        def grasp(self, xyz, heading, jaw, seed, tool):
            if np.array_equal(seed, plan.start):
                raise ValueError("original IK failure")
            return np.array([1., 0., 0., 0., 0., jaw])
        def gripper(self, q):
            pose = np.eye(4)
            pose[2, 3] = .089 - .02*np.sin(np.pi*q[0])**2
            return pose
    move = tabletop.Motion(np.array([.2, -.1, .089]), .09, 26)
    with pytest.raises(ValueError, match="original IK failure"):
        plan._solve_sort_transit(Branches(), move.xyz, move, np.zeros(3))
    assert not plan.diagnostics


@pytest.mark.parametrize("phase", [1, 5])
def test_contact_waypoints_do_not_try_alternate_seeds_or_heights(monkeypatch, phase):
    plan = planner(True)
    q = np.zeros((2, 6))
    obs = {"joint_position":q}
    plan._plan(obs)
    plan.phase = phase
    plan._last_hover["right"] = np.ones(6)
    calls = []
    def reject(xyz, heading, opening, seed, tool):
        calls.append(xyz.copy())
        raise ValueError("contact waypoint unreachable")
    monkeypatch.setattr(tabletop, "kinematics", lambda arm: SimpleNamespace(grasp=reject))
    plan(obs)
    assert len(calls) == 1 and plan.diagnostics["rejection"] == "contact waypoint unreachable"
    np.testing.assert_array_equal(calls[0], plan.motions[phase].xyz)
