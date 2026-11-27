"""Reconstruct the obstructed baseline 67100000 pickup with its URDF, without simulation."""
import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.perception.estimators import PlanarPose
from embodied_project.strategies.tabletop import policy as tabletop
from embodied_project.strategies.tabletop.residual import Residual


RIGHT = ARM_INDEX["right"]
ENTRY = [-.7574772, .5457593, -.7705044, 1.4520099, -.7115938, .8614086]
RED = [.27238756, .02575433]  # recorded front estimate
GREEN = [.21988188, .00833601]  # independently recorded neighboring cube at the same tick


class Poses:
    cameras = ("front",)

    def __init__(self, neighbor):
        self.queries, self.neighbor = [], neighbor

    def estimate(self, obs, colors, diagnostics):
        self.queries.append((obs["images"]["front"], colors))
        poses = {"red": PlanarPose(np.array(RED), 0.)}
        if self.neighbor is not None:
            poses["green"] = PlanarPose(np.asarray(self.neighbor), 0.)
        return poses


def begin(neighbor):
    sensor = Poses(neighbor)
    plan = tabletop.PickPlacePolicy("sort", Residual(), sensor)
    plan.adapt_hover, plan._short_pick = True, "right"
    q = np.zeros((2, 6))
    q[RIGHT] = ENTRY
    return plan, {"joint_position": q, "images": {"front": 92}}


def test_near_neighbor_selects_reachable_clearer_face_using_one_frame():
    plan, obs = begin(GREEN)
    model = tabletop.kinematics("right")
    prior = obs["joint_position"][RIGHT].copy()
    for tick in range(sum(tabletop.SORT_RETRY_PICK_TICKS)):
        obs["joint_position"] = plan(obs)
        q = obs["joint_position"][RIGHT]
        assert np.all((model.limits[0] <= q) & (q <= model.limits[1]))
        if tick < 4:
            assert np.max(np.abs(q-prior)) <= .5
        prior = q.copy()
    report = plan.diagnostics["sort_retry_axis"]
    assert plan.estimator.queries == [(92, ("red", "green"))]
    assert report["selected_quarter_turn"] == 1
    scores = report["candidates"]
    assert scores["0"]["inner_clearance_m"] < 0.
    assert scores["1"]["outer_clearance_m"] > scores["-1"]["outer_clearance_m"] > .010
    assert scores["1"]["table_clearance_m"] > .008
    assert plan.motion_phase == ("right", 4, 0, 28)


def test_far_or_unavailable_neighbor_preserves_every_original_retry_action():
    no_neighbor, obs1 = begin(None)
    far, obs2 = begin([.20, -.07])
    for _ in range(sum(tabletop.SORT_RETRY_PICK_TICKS)):
        obs1["joint_position"], obs2["joint_position"] = no_neighbor(obs1), far(obs2)
        np.testing.assert_array_equal(obs1["joint_position"], obs2["joint_position"])
    report = far.diagnostics["sort_retry_axis"]
    assert report["selected_quarter_turn"] == 0 and set(report["candidates"]) == {"0"}


def test_unreachable_alternates_preserve_original_axis(monkeypatch):
    plan, obs = begin(GREEN)
    model = tabletop.kinematics("right")
    original = model.grasp_face
    def blocked(*args, quarter_turn):
        if quarter_turn:
            raise ValueError("unreachable alternate pose")
        return original(*args, quarter_turn=0)
    monkeypatch.setattr(model, "grasp_face", blocked)
    plan(obs)
    report = plan.diagnostics["sort_retry_axis"]
    assert report["selected_quarter_turn"] == 0
    assert all("infeasible" in report["candidates"][t] for t in ("-1", "1"))


def test_measured_obstructed_descent_abandons_retry_safely():
    plan, obs = begin(GREEN)
    for _ in range(4):
        obs["joint_position"] = plan(obs)
    assert plan.motion_phase == ("right", 1, 0, 12)
    # Simulate an actuator failing to rotate at the hover and already being near the obstacle.
    model = tabletop.kinematics("right")
    from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
    q = model.grasp(np.r_[RED, .020], 0., .55, np.array(ENTRY), pad_midpoint_in_gripper(.55))
    obs["joint_position"][RIGHT] = q
    plan(obs)
    assert plan.sort_recovery_command
    assert plan.diagnostics["sort_retry_rejections"][0]["outcome"] == "skip_arm"
    assert plan.motion_phase[:2] == ("right", 9)
