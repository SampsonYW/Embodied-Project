from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
from embodied_project.strategies.metric_stack import policy
from embodied_project.strategies.tabletop.prior import PAD


Q = np.array([.49,-.67,.735,1.506,.35,.23])


def sight(x, *, raw=None, low=False, offset=0., learned=True):
    # Measurements supplied to the policy are RGB outputs in metres and an encoder reading.
    xy = np.array([x,0.])
    low_prob = .2 if low else .92
    relative = PAD+np.array([offset,0.,0.])-pad_midpoint_in_gripper(Q[5])
    return SimpleNamespace(delta_xy_m=xy,base_delta_xy_m=np.array([x if raw is None else raw,0.]),gap_m=.0008,
        ready_prob=.2,red_visible_prob=low_prob,green_visible_prob=.94,source="two_wrists" if not low else "attachment_green_wrist",
        attachment_valid=True,attachment_local_m=PAD.copy(),attachment_age=32,learned=learned,
        metrics={"red":(np.array([.2+x,-.2]),relative,low_prob),"green":(np.array([.2,-.2]),relative,.94)})


def started(x=.002):
    guard = policy.ReleaseVerification()
    guard.note_intent(sight(x),Q,.12)
    guard.observe(0,sight(x),Q,.12)
    return guard


def test_early_outward_drift_applies_a_single_bounded_offset_without_opening_delay():
    guard = started()
    guard.observe(1,sight(.0028),Q,.14)
    assert not guard.report["triggered"]
    guard.observe(2,sight(.004),Q,.155)
    assert guard.report["trigger"]["completed_open_ticks"]==2
    delta = guard.shift.copy()
    assert -.002 <= delta[0] < -.001 and list(delta[1:])==[0.,0.]
    reference = Q.copy()
    reference[5] = .18
    changed = guard.correct(reference)
    commanded = policy.point(changed,PAD)-policy.point(reference,PAD)
    assert reference[5] == changed[5] and commanded[0]<0
    assert np.linalg.norm(commanded)<=policy.STEP_M+1e-6
    np.testing.assert_allclose(guard.report["applied_xy_m"],commanded[:2])
    guard.observe(3,sight(.008),Q,.17)
    np.testing.assert_array_equal(guard.shift,delta)
    np.testing.assert_array_equal(guard.correct(reference),changed)
    assert guard.report["next_observation"]["completed_open_ticks"]==3


def test_centered_held_cube_opens_at_measured_wrist_pose_then_rejoins_original_endpoint():
    guard = started()
    original = Q[:5] + .035
    endpoint = Q[:5] + .1
    for tick in (1, guard.LAST_OBSERVATION_TICK):
        np.testing.assert_array_equal(guard.wrist_target(tick, original, endpoint), Q[:5])
    halfway = guard.wrist_target(17, original, endpoint)
    assert np.all(halfway > Q[:5]) and np.all(halfway < endpoint)
    np.testing.assert_allclose(guard.wrist_target(policy.OPEN_TICKS, original, endpoint), endpoint)
    outside = started(.009)
    assert outside.wrist_target(1, original, endpoint) is original


@pytest.mark.parametrize("case",["outside","inward","raw_disagrees","weak","detached","unloaded","no_head","too_late","broken_streak"])
def test_abstains_when_dual_vision_initial_alignment_load_or_outward_trend_is_missing(case):
    guard = started(.009 if case=="outside" else .002)
    if case=="no_head":
        guard = policy.ReleaseVerification()
        guard.note_intent(sight(.002,learned=False),Q,.12)
        guard.observe(0,sight(.002),Q,.12)
    for tick,x in enumerate([.0028,.004,.005],1):
        reading = sight(-.0001+x if case=="outside" else x,
                        low=case=="weak" or (case=="broken_streak" and tick==2),
                        raw=-x if case=="raw_disagrees" else None,offset=.03 if case=="detached" else 0.)
        if case=="inward":
            reading = sight(.002-.0004*tick)
        guard.observe(tick+(guard.LAST_CORRECTION_TICK if case=="too_late" else 0),reading,Q,
                      Q[5] if case=="unloaded" else .13)
    assert guard.shift is None and not guard.report["triggered"]
    assert guard.correct(Q) is Q


class Prefix:
    def __init__(self):
        self.planner = self
        self.target = Q.copy()
        self.target[5] = .65
        self.rejected = False

    def reset(self):
        self.calls = 0
        self.diagnostics = {"neural_actions":0}

    @property
    def required_cameras(self):
        return ("front",)

    @property
    def motion_phase(self):
        return ("right",5,0,1) if self.calls==0 else ("right",6,0,15)

    def __call__(self,obs):
        assert set(obs["images"])=={"front"}
        self.calls += 1
        command = np.array(obs["joint_position"],copy=True)
        command[policy.RIGHT,5] = .12
        return command


class Observer:
    def reset(self):
        self.exposures = []

    def observe(self,front,wrist,q,phase,tick,step):
        self.exposures.append((phase,tick))
        return sight(.002 if phase!=7 else [.002,.0028,.004,.005,.006,.006,.005,.004][tick])


def test_online_sac_prepare_act_and_deployment_call_share_clock_and_only_one_release_adjustment():
    states = np.stack((np.zeros(6),Q))
    def run(enabled,use_prepare):
        student = policy.StackPolicy(Prefix(),Observer(),policy.LocalActor())
        assert not student.verify_placement
        student.verify_placement = enabled
        student.reset()
        student.override = lambda _:np.array([0.,0.,0.,1.])
        commands = []
        while student.mode!="hold":
            obs = dict(joint_position=states,images={k:np.zeros((2,3,3),np.uint8) for k in student.required_cameras})
            if use_prepare:
                decision = student.prepare(obs)
                assert student.prepare(obs) is decision
                action = student.override(decision) if decision else None
                commands.append(student.act(obs,action=action))
            else:
                commands.append(student(obs))
        return student,np.stack(commands)
    off,baseline = run(False,False)
    on,corrected = run(True,False)
    trained,from_collector = run(True,True)
    np.testing.assert_array_equal(corrected,from_collector)
    assert len(corrected)==len(baseline)==1+policy.MIN_TICKS+policy.OPEN_TICKS
    np.testing.assert_array_equal(corrected[:,:,5],baseline[:,:,5])
    onset = 1 + policy.MIN_TICKS
    np.testing.assert_array_equal(corrected[:onset],baseline[:onset])
    np.testing.assert_allclose(corrected[onset:onset+2,policy.RIGHT,:5],np.tile(Q[:5],(2,1)),atol=1e-7,rtol=0)
    assert on.release_step==off.release_step==trained.release_step==policy.OPEN_TICKS
    assert on.diagnostics["release_verification"]["triggered"]
    assert all(s[0]!=7 for s in off.observer.exposures)
    assert [t for p,t in on.observer.exposures if p==7] == list(range(8))
    assert on.local_steps==off.local_steps and on.last_action is None
