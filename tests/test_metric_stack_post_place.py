from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
from embodied_project.strategies.metric_stack import post_place as post
from embodied_project.strategies.tabletop.geometry import kinematics


Q = np.array([.18, .03, .08, 1.43, .03, .65])
GREEN = np.array([.255, -.212, .015])


def view(q, xy, *, rise=0., support=GREEN, fresh=True, front_shift=(0.,0.)):
    poses = {"red": support + np.r_[xy, .03+rise], "green": support}
    transform = kinematics("right").gripper(q)
    metrics = {}
    for color, xyz in poses.items():
        relative = transform[:3,:3].T @ (xyz-transform[:3,3]) - pad_midpoint_in_gripper(q[5])
        front = xyz[:2]+front_shift if color=="red" else xyz[:2]
        metrics[color] = (front, relative, .99)
    return SimpleNamespace(source="two_wrists" if fresh else "attachment_front_green",
                           red_visible_prob=.99,green_visible_prob=.99,metrics=metrics)


def settled(xy=(-.009,0.), *, clock=275, q=Q, **options):
    recovery = post.PostPlacement()
    obs = view(q,xy,**options)
    for tick in range(post.SETTLE+1):
        if recovery.wants_frame:
            recovery.observe(obs,q)
        recovery.act(q.copy(),q,clock+tick)
    return recovery


@pytest.mark.parametrize("kwargs,reason", [
    ({"xy":(.003,.001)}, "no_confirmed_supported_offset"),
    ({"rise":.03}, "unstable_or_uncertain_support"),
    ({"front_shift":(.015,0.)}, "unstable_or_uncertain_support"),
    ({"fresh":False}, "no_clear_released_view"),
    ({"q":np.r_[Q[:5],.22]}, "no_clear_released_view"),
    ({"clock":365}, "insufficient_time"),
])
def test_released_cube_requires_fresh_stable_offset_open_jaw_and_enough_time(kwargs,reason):
    recovery = settled(**kwargs)
    assert not recovery.report["attempted"]
    assert recovery.report["result"] == reason


@pytest.mark.parametrize("carried",[True,False])
def test_sidestep_requires_verified_upper_cube_and_uses_its_new_signed_error(carried):
    recovery = settled()
    assert recovery.phase=="clear" and recovery.report["attempted"]
    recovery.begin("lift")
    q = np.r_[Q[:5], .245]
    observation = view(q,(.011,-.002), rise=.013 if carried else .001)
    cmd = q.copy()
    for n in range(post.DURATIONS["lift"]):
        if recovery.wants_frame:
            recovery.observe(observation,q)
        cmd = recovery.act(cmd,q,330+n)
    if carried:
        assert recovery.phase=="center"
        np.testing.assert_allclose(recovery.shift,[-.011,.002],atol=1e-7)
    else:
        assert recovery.phase=="seat" and recovery.report["aborted_lateral_move"]
        np.testing.assert_array_equal(recovery.shift,np.zeros(2))
