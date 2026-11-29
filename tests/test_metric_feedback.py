from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.perception.estimators import PlanarPose
import embodied_project.controllers.stage_feedback as feedback
from embodied_project.controllers.tabletop.geometry import reachable_hover
from embodied_project.controllers.tabletop.planner import make_policy
from embodied_project.controllers.tabletop.parameters import Residual
from embodied_project.workspace import PROJECT_ROOT


@pytest.mark.parametrize("task,red,heading,drop", [
    ("lift", [.170101613, -.184064761], -1., 6),
    ("stack", [.166563094, -.164710864], -5., 12),
])
def test_reported_layouts_enter_reachable_hover_with_original_kinematics(task, red, heading, drop):
    poses = {"red": PlanarPose(np.array(red), np.deg2rad(heading)),
             "green": PlanarPose(np.array([.236940697, -.217664331]), np.deg2rad(1.))}
    estimator = SimpleNamespace(cameras=("front",), estimate=lambda obs, colors, diagnostics: poses)
    residual = Residual.load(PROJECT_ROOT / f"configs/policies/{task}.json", task)
    planner = make_policy(task, residual, estimator)
    joints = np.zeros((2, 6))
    joints[1, 5] = 1.
    obs = {"joint_position": joints}
    planner(obs)
    assert "rejection" in planner.diagnostics
    planner.adapt_hover = True
    planner.reset()
    command = planner(obs)
    assert "rejection" not in planner.diagnostics
    assert planner.diagnostics["hover_adjustments"] == [{"arm": "right", "phase": 0, "drop_mm": drop}]
    assert not np.array_equal(joints, command)


def test_hover_search_keeps_xy_bounded_and_preserves_the_original_error():
    original = np.array([.17, -.18, .08])
    seen = []
    def solve(point):
        seen.append(point.copy())
        raise ValueError(f"unreachable at {point[2]:.3f}")
    with pytest.raises(ValueError, match="at 0.080"):
        reachable_hover(solve, original, {}, "right", 0)
    candidates = np.stack(seen)
    np.testing.assert_allclose(candidates[:, 2], .080 - .003*np.arange(7))
    np.testing.assert_array_equal(candidates[:, :2], np.tile(original[:2], (7, 1)))
    notes = {}
    assert reachable_hover(lambda p: p, original, notes, "right", 3) is original and not notes


def test_feedback_options_preserve_explicit_baselines_and_reject_other_task_features():
    assert feedback.settings("stack", ["verify_grasp", "adaptive_hover"], precision=True) == {
        "adaptive_hover": True, "verify_grasp": True}
    assert feedback.settings("sort", {"overlap_handoff": False}) == {}
    with pytest.raises(ValueError, match="Unsupported"):
        feedback.settings("sort", ["verify_grasp"])
    with pytest.raises(ValueError, match="Unsupported"):
        feedback.settings("stack", ["verify_release"])
    with pytest.raises(ValueError, match="boolean"):
        feedback.settings("lift", {"verify_grasp": "false"})
