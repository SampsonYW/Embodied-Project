import numpy as np
import pytest

from embodied_project.strategies.metric_contact.sort_grasp import SortGraspCheck


def reading(pad_z,cube_z,*,wrist=1.,front=True,width=.034):
    pad=np.array([.25,-.05,pad_z])
    cube=np.array([.25,-.05,cube_z])
    return dict(pad=pad,cube=cube,relative=cube-pad,front_xy=cube[:2],table_ray_xy=cube[:2],
                front_peak=.99 if front else .2,front_area=25 if front else 1.,visible=wrist,jaw_width_m=width)


@pytest.mark.parametrize("arm,color",[("right","red"),("left","green")])
def test_following_block_advances_and_block_left_on_table_stops(arm,color):
    for carried in (True,False):
        gate=SortGraspCheck(arm)
        assert gate.required_cameras==("front",arm+"_wrist") and gate.color==color
        assert gate.update(reading(.020,.015),0,26)=="uncertain"
        for t in (2,4,6,8,10):
            z=.020+.004*t
            outcome=gate.update(reading(z,z-.005 if carried else .015,width=.034 if carried else .025),t,26)
        assert outcome==("carried" if carried else "miss")
        assert gate.blocks_transit != carried


def test_end_of_lift_stays_closed_and_unseen_until_new_evidence_during_hold():
    gate=SortGraspCheck("right")
    gate.update(reading(.020,.015),0,26)
    for t in (22,24,25):
        gate.update(reading(.082,.077,wrist=.2,front=False),t,26)
    assert gate.blocks_transit and gate.needs_hold(25,26)
    for t in (26,27):
        assert gate.wants_frame(t,26)
        assert gate.update(reading(.082,.077,front=False),t,26)=="uncertain"
    assert gate.update(reading(.082,.077,front=False),28,26)=="carried"
    assert not gate.needs_hold(28,26)
    # An especially high peak with inconsistent direction and a closed empty jaw cannot
    # confirm a lift in an occluded overhead view.
    assert gate.update(reading(.082,.104,front=False,width=.024),29,26)=="uncertain"
    assert gate.blocks_transit


def test_invalid_or_camera_absent_state_abstains_and_clears_vote_history():
    gate=SortGraspCheck("left")
    gate.update(reading(.020,.015),0,26)
    gate.update(reading(.050,.045),6,26)
    r=reading(.055,.050)
    r["visible"]=np.nan
    assert gate.update(r,8,26)=="uncertain" and gate.carried_votes==0
    assert gate.update(reading(.055,.050),10,26)=="uncertain"
    assert gate.update(reading(.063,.058),12,26)=="carried"


@pytest.mark.parametrize("scenario,expected", [
    ("attached", "carried"), ("stationary_cube", "uncertain"), ("wrong_pick", "uncertain"),
    ("empty_jaw", "uncertain"), ("wrist_hidden", "uncertain"), ("front_disagrees", "uncertain"),
])
def test_withheld_front_needs_a_matching_grasp_and_sustained_loaded_wrist_motion(scenario, expected):
    pick = [.34, -.05] if scenario == "wrong_pick" else [.25, -.05]
    gate = SortGraspCheck("right", pick_xy=pick)
    def observe(tick, pad_z):
        cube_z = .015 if scenario == "stationary_cube" else pad_z-.005
        row = reading(pad_z, cube_z, front=False, wrist=.1 if scenario == "wrist_hidden" else .99,
                      width=.025 if scenario == "empty_jaw" else .034)
        row["front_xy"] = np.array([.39, -.05]) if scenario == "front_disagrees" else np.full(2, np.nan)
        return gate.update(row, tick, 26)
    assert observe(0, .020) == "uncertain"
    assert observe(2, .060) == "uncertain"
    assert observe(4, .065) == "uncertain"
    assert observe(6, .070) == expected
    assert gate.diagnostics["last"]["anchored_pick"] == (scenario == "attached")
