from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from embodied_project.sim.actuation import JointActuator
from embodied_project.strategies.metric_contact.gripper_geometry import PAD_POINTS
from embodied_project.strategies.metric_contact.sort_wrist_probe import (
    FIXED, MOVING, GraspEvents, Prefix, WristProbe, association, compare_prefix, geometry, signed_error,
)


def test_labels_rotate_from_pad_midpoint_and_axis_signs():
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    fixed = np.eye(4)
    fixed[:3, :3] = rotation
    moving = fixed.copy()
    fixed[:3, 3] = np.array([.13, -.3, .4]) - rotation @ PAD_POINTS[FIXED][:3]
    moving[:3, 3] = np.array([.13, -.26, .4]) - rotation @ PAD_POINTS[MOVING][:3]
    cube = np.eye(4)
    cube[:3, 3] = [.15, -.25, .39]
    truth, axes, jaw, width = geometry(cube, fixed, moving)
    np.testing.assert_allclose(truth, [.03, -.02, -.01], atol=1e-12)
    assert width == pytest.approx(.04)
    est = truth + [.001, -.002, .003]
    errors = signed_error(est, truth, axes, jaw)
    assert errors == pytest.approx(dict(jaw_mm=1., across_mm=-2., up_mm=3., norm_mm=np.sqrt(14.)))
    assert signed_error(est, truth, axes, np.array([0., 0., 1.]))["across_mm"] is None


@pytest.mark.parametrize("treatment", [None, "right", "left"])
def test_oracle_changes_only_one_xyz_at_the_sensor_refresh(treatment):
    base = {"red": (np.array([.21, .20]), np.array([.04, .01, -.02], np.float32), .37),
            "green": (np.array([-.1, .01]), np.array([.02, -.03, .01], np.float32), .83)}
    class Sensor:
        def measure(self, front, wrist, q, arm):
            return base
    truth = np.array([.009, .012, .016])
    tap = WristProbe(Sensor(), treatment, lambda arm: (truth.copy(), np.eye(3), np.array([1., 0., 0.]), .045), Prefix())
    for arm, target, other in (("right", "red", "green"), ("left", "green", "red")):
        for phase in (1, 2, 5, 6):
            tap.begin(10, (arm, phase, 0, 20))
            measured = tap.measure(None, None, None, arm)
            changed = arm == treatment and phase in (1, 2)
            assert (measured is not base) == changed
            assert measured[other] is base[other]
            assert measured[target][0] is base[target][0]
            assert measured[target][2] == base[target][2]
            expected = truth.astype(np.float32) if changed else base[target][1]
            np.testing.assert_array_equal(measured[target][1], expected)
            if phase in (1, 2):
                decision = SimpleNamespace(arm=arm, phase=phase, tick=0)
                tap.record(decision)
                tap.begin(11, (arm, phase, 1, 20))
                truth[0] += .001
                tap.record(SimpleNamespace(arm=arm, phase=phase, tick=1))
                fresh, held = tap.readings[arm][-2:]
                assert (fresh["reading_age_steps"], held["reading_age_steps"]) == (0, 1)
                assert abs(held["used_error"]["jaw_mm"] - fresh["used_error"]["jaw_mm"]) == pytest.approx(1.)
                assert held["predicted_rel_m"] == base[target][1].tolist()
                if changed:
                    assert fresh["used_error"]["norm_mm"] < 1e-5
                    assert held["used_error"]["norm_mm"] == pytest.approx(1., abs=1e-5)
    assert set(tap.first) == {"left", "right"}


def make_run(early_command=0., first_arm_reached=True, changed_rgb=False):
    trace = Prefix()
    apply = trace.actuator(JointActuator(["left", "right"], 88, .003))
    cmd = np.zeros((2, 6), dtype=np.float32)
    trace.add("rgb", "front", np.array([25], np.uint8))
    first = {}
    if first_arm_reached:
        first["right"] = trace.snapshot()
    cmd[0, 0] = early_command
    apply(cmd)
    trace.add("rgb", "left_wrist", np.array([31 + int(changed_rgb)], np.uint8))
    first["left"] = trace.snapshot()
    apply(cmd)
    return dict(condition={"actuator_seed": 88}, first_pick=first, complete=trace.snapshot(), _noise_draws=trace.noise_draws)


def test_left_prefix_includes_entire_right_leg_and_first_left_image():
    ref = make_run()
    assert compare_prefix(ref, make_run(), "left")["matched"]
    other = make_run(.025)
    assert compare_prefix(ref, other, "right")["matched"]
    comparison = compare_prefix(ref, other, "left")
    assert not comparison["matched"] and set(comparison["differing"]) == {"issued", "applied"}
    assert comparison["common_noise_steps"] == 2
    assert compare_prefix(ref, make_run(changed_rgb=True), "left")["differing"] == ["rgb"]
    assert "reach" in compare_prefix(ref, make_run(first_arm_reached=False), "right")["differing"]
    missing = make_run(first_arm_reached=False)
    assert compare_prefix(missing, make_run(first_arm_reached=False), "right")["matched"]
    assert not compare_prefix(missing, make_run(.025, first_arm_reached=False), "right")["matched"]
    changed_noise = make_run()
    changed_noise["_noise_draws"][1] = b"x"
    assert compare_prefix(ref, changed_noise, "right")["differing"] == ["noise_draws"]


def test_noise_tap_preserves_actual_applied_targets_and_streaks_require_both_pads():
    cmds = np.arange(12, dtype=np.float32).reshape(2, 6) / 15.
    plain = JointActuator(["left", "right"], 903, .003)
    trace = Prefix()
    tap = trace.actuator(JointActuator(["left", "right"], 903, .003))
    for _ in range(5):
        np.testing.assert_array_equal(tap(cmds), plain(cmds))
    assert len(trace.noise_draws) == trace.commands == 5
    events = GraspEvents()
    for tick, pads in enumerate([(True, False), (True, True)]):
        events.observe("left", 2, tick, 2, tick+1, *pads, .02, False)
    for side, flags in (("left", [True, False, True]), ("right", [True, True, True])):
        for tick, moving in enumerate(flags):
            events.observe(side, 3, tick, 3, tick+3, True, moving, .051, False)
    assert events.arms["left"]["close"]["both_pads"]
    assert events.arms["left"]["first_both_step"] == 2
    assert not events.arms["left"]["lift"]["verified_lift"]
    assert events.arms["right"]["lift"]["verified_lift"]


def test_error_associations_use_one_physical_decision_per_layout():
    def sample(tick, value):
        return dict(phase=2, tick=tick, reading_age_steps=tick % 2,
                    error=dict(jaw_mm=value, across_mm=0., up_mm=0., norm_mm=abs(value)))
    row = dict(arms={"left": dict(close={"both_pads":True}, lift={"verified_lift":False})}, first_pick={"left":{}},
               success=False, in_target={"left":False}, readings={"left":[sample(0,1.), sample(1,10.)]})
    other = dict(row, readings={"left":[sample(0,-3.)]})
    groups = association([{"runs":{"reference":row}}, {"runs":{"reference":other}}], "left")
    last = groups["phase2/last_decision/lift_verified/0"]
    assert last["layouts"] == 2 and last["jaw_mm"]["median_abs"] == pytest.approx(6.5)
    assert groups["phase2/last_refresh/close_both/1"]["jaw_mm"]["median_abs"] == pytest.approx(2.)
