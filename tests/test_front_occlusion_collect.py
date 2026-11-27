import numpy as np

from embodied_project.strategies.metric_contact.front_occlusion_collect import (
    aim_joint_pose, evidence_name, ray_basis, sweep_prop,
)
from embodied_project.strategies.tabletop.geometry import kinematics


def test_projected_robot_pose_is_joint_limited_and_reaches_the_requested_link_point():
    model = kinematics("right")
    goal = np.array([.22, -.38, .34, .33, -.2, .52])
    point = np.array([-.006, 0, -.035])
    tip = model.gripper(goal)
    target = tip[:3, 3] + tip[:3, :3] @ point
    recovered = aim_joint_pose(model, goal+[.05, .08, -.06, 0, .02, .1], point, target, .52)
    assert np.all(recovered >= model.limits[0]) and np.all(recovered <= model.limits[1])
    tf = model.gripper(recovered)
    assert np.linalg.norm(tf[:3, 3] + tf[:3, :3]@point - target) < .002
    assert recovered[5] == .52
    ray, side = ray_basis(np.array([.04, -.12, .40]), np.array([.12, -.1, .015]), np.random.default_rng(30))
    np.testing.assert_allclose([np.linalg.norm(ray), np.linalg.norm(side), np.dot(ray, side)], [1, 1, 0], atol=1e-12)


def test_side_control_keeps_the_same_prop_in_view_and_the_whole_target_reference_mask():
    rows = []
    mask = np.array([[255, 63]], np.uint8)
    ref = {"front_area_px": np.array([50.]), "front_mask_bits": mask}
    def at(delta, variant):
        radius = np.linalg.norm(delta)
        area = max(0., min(50., (radius-.023)*2500.))
        row = dict(front_area_px=np.array([area]), prop_front_area_px=22. if delta[1] > 0 else 0.,
                   front_mask_bits=mask.copy() if area == 50. else np.zeros_like(mask),
                   target_evidence=evidence_name(int(area >= 1.), area), occlusion_variant=variant)
        rows.append(row)
        return row
    assert sweep_prop(at, np.array([0, 0, 1.]), np.array([1., 0, 0]), ref, 0)
    side, = [r for r in rows if r["occlusion_variant"] == "prop_side_control"]
    assert side["prop_front_area_px"] >= 1. and side["front_area_px"][0] == 50.
    assert {r["target_evidence"] for r in rows} == {"clear", "partial", "hidden"}
    assert all(r["occlusion_variant"] != "prop_side_control" for r in rows if r["prop_front_area_px"] == 0)


def test_failure_to_render_a_side_control_is_reported_with_the_measured_evidence():
    statuses = []
    def at(delta, variant):
        row = dict(front_area_px=np.array([1.]), front_mask_bits=np.ones((1, 1), np.uint8),
                   prop_front_area_px=4., target_evidence=evidence_name(1,1.), occlusion_variant=variant)
        statuses.append(row)
        return row
    ref = {"front_area_px": np.array([48.]), "front_mask_bits": np.ones((1, 1), np.uint8)}
    assert not sweep_prop(at, np.array([0., 0, 1.]), np.array([1., 0, 0]), ref, 0)
    assert {r["target_evidence"] for r in statuses} == {"partial"}
    assert all(r["occlusion_variant"] != "prop_side_control" for r in statuses)
