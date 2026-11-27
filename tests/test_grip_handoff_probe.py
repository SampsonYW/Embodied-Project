from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.conventions import ARM_INDEX
from embodied_project.strategies.metric_contact import grip_handoff_probe as probe


@pytest.mark.parametrize("kind,ramp", [(probe.PickPlacePolicy,.76), (probe.StackPolicy,.6)])
def test_previous_jaw_only_changes_the_interpolation_origin(kind, ramp):
    planner = object.__new__(kind)
    planner.diagnostics = {}
    planner.demo = SimpleNamespace(ramp=ramp)
    planner.start, planner.target = np.zeros(6), np.zeros(6)
    planner.start[5], planner.target[5] = .43, .09
    previous = .055
    row = ARM_INDEX["right"]
    for tick in (0, 6, 25):
        f = min(1.,(tick+1)/(ramp*26))
        original = np.arange(12,dtype=float).reshape(2,6)/10
        original[row,5] = .43+f*(.09-.43)
        phase = ("right",3,tick,26)
        fixed = probe.grip_command(original,planner,phase,("right",previous),"right")
        expected = original.copy()
        expected[row,5] = previous+f*(.09-previous)
        np.testing.assert_allclose(fixed,expected,rtol=0,atol=1e-15)
        assert probe.grip_command(original,planner,phase,None,"left") is original
        assert probe.grip_command(original,planner,("right",2,tick,26),None,"right") is original
        if tick == 0:
            assert abs(fixed[row,5]-previous)<.003 and original[row,5]-previous>.3
        if tick == 25:
            np.testing.assert_array_equal(fixed,original)
    with pytest.raises(ValueError,match="no longer matches"):
        probe.jaw_from_previous(.2,.43,.09,.055,1/19.76)


def make_trace():
    row = ARM_INDEX["right"]
    n = 10
    q = np.zeros((n,2,6),np.float32)
    phase = np.full((n,4),-1)
    phase[1:3] = [(row,2,0,2),(row,2,1,2)]
    phase[3:7] = [(row,3,i,4) for i in range(4)]
    poses = np.zeros((n,1,7))
    poses[...,3]=1.
    data = dict(q=q, qvel=np.zeros((n,1,6)), requested=q.copy(), nominal=q.copy(), executed=q.copy(),
                cube_pose=poses,cube_velocity=np.zeros((n,1,6)),noise=q.copy(),phase=phase,
                pads=np.array([0,2,2,2,2,2,2,0,0,0])[:,None],
                bottom_m=np.array([0,0,0,.051,.053,.052,.054,.037,.004,.002])[:,None],
                impulses=np.ones((n,1,2)),cube_minus_pad_mid_local_m=np.zeros((n,1,3)))
    data["metadata"] = dict(seed=71,signature="probe",branch="reference",strength=1.,steps=n-1,
        arms={"right":probe.arm_events(data,"right",0)},success=True,handoff_frames=0,
        condition=dict(sha256="case",inertias=[[1.,2.,3.]]))
    return data


def test_contacts_clearance_and_intended_release_have_distinct_outcomes():
    trace = make_trace()
    event = trace["metadata"]["arms"]["right"]
    assert event["close_two_pad_streak"] == 2 and event["close_step"] == 2
    assert event["verified_5cm"] and event["ever_verified_5cm"]
    assert event["first_physical_drop_after_verified_before_lower_step"] == 8
    assert not event["closed_then_lost_two_pads"]
    trace["phase"][7] = (ARM_INDEX["right"],5,0,3)
    assert not probe.arm_events(trace,"right",0,"stack")["dropped_after_verified_before_lower"]
    trace["pads"][3:7] = 1
    event = probe.arm_events(trace,"right",0)
    assert event["closed_then_lost_two_pads"] and not event["closed_then_zero_pads"]
    assert event["first_loss_of_two_pad_step"] == 3 and event["initial_two_pad_lift_ticks"] == 0
    assert event["reached_5cm"] and not event["ever_verified_5cm"]


def test_paired_validation_uses_whole_prefix_all_commands_and_actual_noise():
    ref = make_trace()
    alt = deepcopy(ref)
    alt["metadata"].update(branch="right",handoff_frames=4,success=False)
    alt["requested"][3:6,ARM_INDEX["right"],5] -= .18
    alt["cube_pose"][:,:,3:] *= -1  # quaternion sign has no physical meaning
    result = probe.pair_result(ref,alt,"right")
    assert result["matched"] and result["exercised"]
    assert result["prefix"]["through_step"] == 2
    assert probe.summarize([result])["official_success_all_matched"]["lost"] == [71]
    alt["q"][1,ARM_INDEX["right"],0] += .05
    assert not probe.compare_prefix(ref,alt,"right")["matched"]
    alt["q"][1] = ref["q"][1]
    alt["noise"][6,ARM_INDEX["right"],0] += .01
    assert not probe.compare_prefix(ref,alt,"right")["gates"]["noise"]
    alt["noise"][6] = ref["noise"][6]
    alt["requested"][3,ARM_INDEX["right"],4] += .01
    assert not probe.pair_result(ref,alt,"right")["matched"]


def test_one_branch_can_resume_without_mixing_sources_or_old_layouts(tmp_path):
    ref = make_trace()
    path = tmp_path/"scene-000000071.npz"
    probe._publish(path,ref)
    saved = probe._load(path,"probe",71,"reference")
    assert probe.compare_prefix(ref,saved,"right")["matched"]
    with pytest.raises(ValueError,match="Wrong frozen"):
        probe._load(path,"changed",71,"reference")
    receipt = tmp_path/"old.json"
    receipt.write_text(json.dumps(dict(previously_exposed_layouts=[70],training_seed_domains=[[100,10]])))
    probe._check_exclusions([71],[receipt])
    for seed in (70,104):
        with pytest.raises(ValueError,match="overlap"):
            probe._check_exclusions([seed],[receipt])
