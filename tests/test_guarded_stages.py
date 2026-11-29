from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.conventions import ARM_INDEX
from embodied_project.evaluation.rollout import play_episode
from embodied_project.perception.estimators import PlanarPose, PoseUnavailable
import embodied_project.policy.contact.policy as contact
from embodied_project.controllers.pickup_guard import PickupGuard
import embodied_project.controllers.tabletop.planner as tabletop
import embodied_project.controllers.tabletop.stack as prior
from embodied_project.controllers.tabletop.acquisition import TargetAcquisition, camera_clear_pose, clear_of_shared_area
from embodied_project.controllers.tabletop.parameters import Residual


class Front:
    cameras = ("front",)

    def estimate(self, obs, colors, diagnostics):
        visible = obs["images"]["front"]
        missing = set(colors) - visible.keys()
        if missing:
            raise PoseUnavailable("Missing " + ",".join(sorted(missing)))
        return {color: PlanarPose(np.array(visible[color]), 0.) for color in colors}


POSES = dict(red=[.22, -.16], green=[.20, -.17])


@pytest.fixture
def planner(monkeypatch):
    def grasp(xyz, heading, opening, seed, tool):
        return np.r_[xyz, .2, .1, opening]
    model = SimpleNamespace(limits=(np.full(6, -4.), np.full(6, 4.)), grasp=grasp)
    monkeypatch.setattr(tabletop, "kinematics", lambda arm: model)
    monkeypatch.setattr(prior, "kinematics", lambda arm: model)
    monkeypatch.setattr(prior, "translated", lambda arm, reference, offset, yaw: np.array(reference, copy=True))
    def build(task):
        result = tabletop.make_policy(task, Residual(), Front())
        result.guarded_stages = True
        return result
    return build


def reading(q, visible):
    return dict(joint_position=q.copy(), images={"front": visible, "right_wrist": 0, "left_wrist": 0})


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
def test_flicker_and_a_location_jump_require_two_consistent_frames(planner, task):
    policy = planner(task)
    q = np.zeros((2, 6))
    for visible in ({}, POSES, {}, POSES, dict(POSES, red=[.30, -.16])):
        assert policy.required_cameras == ("front",)
        q = policy(reading(q, visible))
        assert policy.needs_image
    q = policy(reading(q, dict(POSES, red=[.301, -.16])))
    assert not policy.needs_image and policy.motion_phase[1:3] == (0, 1)
    assert policy.diagnostics["target_acquisition"][0]["outcome"] == "recovered"
    policy.reset()
    policy(reading(q, POSES))
    assert policy.motion_phase[1:3] == (0, 1) and "target_acquisition" not in policy.diagnostics


@pytest.mark.parametrize("task,arms", [("lift", ["right"]), ("stack", ["right"]), ("sort", ["right", "left"])])
def test_permanent_or_flickering_loss_ends_in_normal_rollout(planner, task, arms):
    policy = planner(task)
    frames = []
    q = np.zeros((2, 6))
    class Env:
        def reset(self, seed):
            self.tick = 0
            return reading(q, {}), {"task_metrics": {"success": False}}
        def step(self, action):
            self.tick += 1
            assert self.tick <= len(arms)*TargetAcquisition.LIMIT
            # An isolated positive frame cannot reset the overall deadline.
            visible = POSES if self.tick % 3 == 1 else {}
            return reading(action, visible), 0., False, False, {"task_metrics": {"success": False}}
    result = play_episode(Env(), policy, 0, observe=lambda t, obs, info: frames.append(info))
    assert result.termination_reason == "target_unavailable" and not result.success
    assert result.num_steps == TargetAcquisition.LIMIT*len(arms)
    events = policy.diagnostics["target_acquisition"]
    assert [e["arm"] for e in events] == arms
    assert events[-1]["outcome"] == "end_episode"
    assert frames[-1]["episode_end"] and frames[-1]["control_failure"] == result.termination_reason
    assert sum(f["episode_end"] for f in frames) == 1


def test_missing_red_frees_sort_left_arm_and_retraction_preserves_grip(planner):
    policy = planner("sort")
    q = np.zeros((2, 6))
    policy(reading(q, {}))
    policy.command[ARM_INDEX["right"], :5] = .6
    policy.command[ARM_INDEX["right"], 5] = .21
    q = policy.command.copy()
    policy.acquisition.reset()
    for _ in range(TargetAcquisition.LIMIT):
        q = policy(reading(q, {"green": POSES["green"]}))
    assert policy.leg == 1
    np.testing.assert_allclose(q[ARM_INDEX["right"]], [0., 0., 0., 0., 0., .21])
    q = policy(reading(q, POSES))
    assert policy.motion_phase[:3] == ("left", 0, 1)
    assert "control_failure" not in policy.diagnostics


@pytest.mark.parametrize("arm,direction", [("right", 1.), ("left", -1.)])
def test_camera_clear_moves_the_parked_arm_outward_and_keeps_the_jaw(arm, direction):
    home = np.array([0., 0., 0., 0., 0., .34])
    target = camera_clear_pose(arm, home, home)
    assert target[0] == pytest.approx(direction*np.deg2rad(7))
    np.testing.assert_array_equal(target[1:], home[1:])
    assert clear_of_shared_area(arm, target)


def test_obstructed_sort_right_arm_cannot_hand_over(planner):
    policy = planner("sort")
    q = np.zeros((2, 6))
    policy(reading(q, {}))
    q[ARM_INDEX["right"], 0] = -.6  # Encoder still sees the right wrist in the shared workspace.
    assert not clear_of_shared_area("right", q[ARM_INDEX["right"]])
    for _ in range(TargetAcquisition.LIMIT-1):
        policy(reading(q, {}))
    assert policy.finished and policy.leg == 0
    assert policy.diagnostics["control_failure"] == "right_arm_not_clear"


def test_stack_requires_both_current_targets_after_occlusion(planner):
    policy = planner("stack")
    q = np.zeros((2, 6))
    for tick in range(TargetAcquisition.LIMIT):
        color = ("green", "red")[tick % 2]
        q = policy(reading(q, {color: POSES[color]}))
    assert policy.rejected and policy.diagnostics["control_failure"] == "target_unavailable"


def test_unreachable_first_waypoint_retries_ik_only_after_retraction(planner, monkeypatch):
    policy = planner("stack")
    calls = []
    def unreachable(*_):
        calls.append(True)
        raise ValueError("outside joint limits")
    monkeypatch.setattr(prior, "translated", unreachable)
    q = np.zeros((2, 6))
    for tick in range(TargetAcquisition.LIMIT):
        q = policy(reading(q, POSES))
        if policy.rejected:
            break
    assert TargetAcquisition.RETRACT <= tick < TargetAcquisition.LIMIT
    assert len(calls) == 2 and policy.diagnostics["control_failure"] == "target_unreachable"


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
def test_actual_last_close_sets_lift_origin_without_changing_trajectory_endpoint(planner, task):
    macro = planner(task)
    sensor = SimpleNamespace(measure=lambda *_: {})
    controller = contact.MetricPolicy(macro, sensor, None, task)
    q = np.zeros((2, 6))
    row = ARM_INDEX["right"]
    while not (macro.motion_phase and macro.motion_phase[1] == 3):
        obs = reading(q, POSES)
        decision = controller.prepare(obs)
        correction = np.array([0., 0., 0., 0., 0., -.7]) if decision else None
        q = controller.act(obs, action=correction)
    closed = q[row, 5]
    duration = macro.motion_phase[3]
    q[row, 5] = closed + .19  # A loaded jaw does not reach its requested closure.
    q = controller(reading(q, POSES))
    assert macro.start[5] == pytest.approx(closed)
    target = macro.target.copy()
    ramp = macro.demo.ramp if task == "stack" else .76
    np.testing.assert_allclose(q[row], macro.start + (target-macro.start)/(ramp*duration), atol=1e-6)
    for _ in range(duration-1):
        q = controller(reading(q, POSES))
    np.testing.assert_allclose(q[row], target, atol=1e-6)


def test_stack_uncertain_or_repeated_miss_never_starts_transport(planner, monkeypatch):
    class Check:
        def __init__(self, arm):
            self.diagnostics = {}
        def observe(self, sensor, obs, tick, duration):
            return obs["verdict"]
    monkeypatch.setattr("embodied_project.controllers.pickup_guard.SortGraspCheck", Check)
    macro, guard = planner("stack"), PickupGuard("stack")
    macro.index, macro.tick = 3, macro.demo.phases[3][-1]-1
    for _ in range(guard.grace):
        assert guard.advance(macro, None, {"verdict": "uncertain"})
    assert not guard.advance(macro, None, {"verdict": "uncertain"})
    assert macro.rejected and macro.diagnostics["control_failure"] == "carry_unconfirmed"
    macro.reset()
    guard.reset()
    for attempt in range(2):
        macro.index, macro.tick = 3, 10
        assert not guard.advance(macro, None, {"verdict": "miss"})
        assert macro.grasp_retries == 1
        if attempt == 0:
            assert macro.motion_phase[1:3] == (0, 0)
    assert macro.rejected and macro.diagnostics["control_failure"] == "grasp_missed"
