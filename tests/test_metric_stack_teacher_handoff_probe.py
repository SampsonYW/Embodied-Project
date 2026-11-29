from dataclasses import replace

import numpy as np
import pytest

from embodied_project.strategies.control import observation_conditions, simulation
from embodied_project.strategies.metric_stack import teacher_handoff_probe as probe


def test_suffix_handoff_switches_motion_and_vote():
    bc=np.array([0.,.7,0.,-1.],np.float32)
    expert=np.array([-.1,0.,0.,1.],np.float32)
    sensed=np.array([0.,0.,.0005],np.float32)
    assert probe.selected_action("bc",None,17,bc,expert,sensed) is bc
    assert probe.selected_action("teacher_8",8,7,bc,expert,sensed) is bc
    np.testing.assert_array_equal(probe.selected_action("teacher_8",8,8,bc,expert,sensed),expert)
    visible=probe.selected_action("visual_0",0,0,bc,expert,sensed)
    np.testing.assert_allclose(visible,[0.,0.,0.,1.],atol=1e-6)


def test_empty_decision_shard_records_failed_episode(tmp_path):
    path=probe.write_windows(tmp_path,2,"bc",[],"bc-digest","condition-digest",False)
    with np.load(path,allow_pickle=False) as z:
        assert z["windows"].shape==(0,4,48) and z["expert_actions"].shape==(0,4)
        assert z["teacher_control"].dtype==bool and z["tick"].dtype==np.int32
        assert not z["success"].item() and z["seed"].item()==2
        assert z["bc_sha256"].item()=="bc-digest" and z["condition_sha256"].item()=="condition-digest"


def test_reports_simultaneous_visual_error_and_no_intervention():
    open_frame=dict(true_error_m=[.009,0.,.001],visual_error_m=[.003,0.,-.002],supported=True)
    base=dict(success=False,entry=None,takeover_decisions=0,release_started=True,release_by_vote=False,
              final_xy_m=.009,final_supported=True,before_open=open_frame,audit={"matched":True})
    changed=dict(base,success=True,final_xy_m=.004,takeover_decisions=3)
    rows=[dict(seed=2,branches={"bc":base,"teacher_8":changed}),
          dict(seed=5,branches={"bc":base,"teacher_8":dict(changed,audit={"matched":False})})]
    scored=probe.summarize(rows,probe.branch_specs([8]))
    assert scored["teacher_8"]["gains"]==[2] and scored["teacher_8"]["unmatched"]==[5]
    assert scored["bc"]["actual_takeovers"]==0
    view=scored["bc"]["geometry"]["before_open"]
    assert view["visually_within_6mm_but_physically_outside"]==2
    np.testing.assert_allclose([view["median_xy_measurement_error_mm"],view["median_abs_gap_measurement_error_mm"]],[6.,3.])


def test_native_receipt_compares_both_cameras_and_native_reset():
    settings = observation_conditions.scene_record("stack", 2, "strong")
    case = simulation.Case({}, settings["mounts"], settings["images"], 2, 2)
    expected = probe.native_evidence(2)
    assert expected == probe.native_evidence(2, case)
    assert expected["action_noise_std_rad"] == 0 and expected["camera_profile"] == probe.CAMERA_PROFILE
    assert {"front", "right_wrist"} <= case.optics.keys()
    for changed in (replace(case, scene={"reserve_rotated_footprint": True}), replace(case, actuator_seed=5),
                    replace(case, mounts={}), replace(case, optics={**case.optics, "right_wrist": {}})):
        with pytest.raises(ValueError, match="reset or camera"):
            probe.native_evidence(2, changed)
    with pytest.raises(ValueError, match="full-strength"):
        probe.native_evidence(0)


def test_resume_keeps_legacy_receipt_and_rejects_changed_controls_or_profile():
    current = dict(probe_sha256="new-cli", policy_sha256=probe.OPT_IN_CLEAR_POLICY, noise_rad=.003, feedback={})
    original = dict(current, probe_sha256=probe.LEGACY_PROBE, policy_sha256=probe.PRE_CLEAR_POLICY, seeds=[2])
    resumed, actual = probe.resumed_protocol(original, current, [2, 5])
    assert resumed == dict(original, seeds=[2, 5])
    assert actual == dict(probe_sha256="new-cli", policy_sha256=probe.OPT_IN_CLEAR_POLICY)
    for changed in (dict(current, **probe.native_protocol()), dict(current, feedback={"clear_release_v1": True}),
                    dict(current, policy_sha256="unknown"), dict(current, noise_rad=0.)):
        with pytest.raises(ValueError, match="different experiment"):
            probe.resumed_protocol(original, changed, [2, 5])
    native = dict(current, **probe.native_protocol())
    assert probe.resumed_protocol(dict(native, seeds=[2]), native, [2, 5]) == (dict(native, seeds=[2, 5]), {})
    with pytest.raises(ValueError, match="different experiment"):
        probe.resumed_protocol(dict(native, seeds=[2, 5]), native, [5])
