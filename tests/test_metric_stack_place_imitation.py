from types import SimpleNamespace

import numpy as np
import torch

from embodied_project.strategies.metric_stack import collect, policy
from embodied_project.strategies.tabletop.prior import PAD


def test_native_expert_layouts_match_the_camera_only_sampler():
    seeds = collect.collection_seeds(750300000, 288, True)
    assert len(set(seeds)) == 288
    assert [sum(s % 3 == i for s in seeds) for i in range(3)] == [96, 0, 192]
    assert set(seeds).isdisjoint(collect.collection_seeds(753300000, 72, True))
    assert collect.collection_seeds(7, 4, False) == [7, 8, 9, 10]


def test_privileged_red_minus_green_changes_sign_once_at_the_action_boundary():
    q = np.array([.1,-.2,.5,1.,0.,.12])
    behind = collect.expert_action([-.016,0.],.003,q,q,PAD)
    above = collect.expert_action([0.,0.],.009,q,q,PAD)
    ready = collect.expert_action([.003,-.001],.001,q,q,PAD)
    assert behind[0] > .99 and behind[3] == -1
    assert above[2] < -.99 and above[3] == -1
    assert ready[0] < 0 < ready[1] and ready[3] == 1
    for a in (behind,above,ready):
        assert np.linalg.norm(a[:3]) <= 1.000001


def test_centered_cube_stays_still_under_gripper_load():
    measured = np.array([-.10, -.51, .68, 1.24, -.26, .25])
    drive = measured.copy()
    drive[3] += .15
    assert np.linalg.norm(policy.point(drive, PAD) - policy.point(measured, PAD)) > .01
    action = collect.expert_action([0., 0.], .0005, measured, drive, PAD)
    np.testing.assert_allclose(action, [0., 0., 0., 1.], atol=1e-6)


def test_continuous_policy_ball_transform_matches_the_sac_density():
    test = torch.tensor([.35,-.65,.2,.4],dtype=torch.float64,requires_grad=True)
    jac = torch.autograd.functional.jacobian(lambda v: policy.project_cube(v)[0],test)
    out,ld = policy.project_cube(test)
    torch.testing.assert_close(ld,torch.linalg.slogdet(jac)[1])
    torch.testing.assert_close(out[:3].norm(),test[:3].abs().max())
    assert out[3] == test[3]


class Prefix:
    def __init__(self):
        self.planner = self
        self.rejected = False
        self.target = np.array([.2,-.2,.4,1.,0.,.65])

    def reset(self):
        self.diagnostics = {"neural_actions":0}
        self.n = 0

    @property
    def motion_phase(self):
        return ("right",5,0,1) if self.n==0 else ("right",6,0,15)

    @property
    def required_cameras(self):
        return ("front",)

    def __call__(self,obs):
        assert set(obs["images"])=={"front"}
        self.n += 1
        return obs["joint_position"].copy()


class Observer:
    def reset(self):
        self.exposures = []

    def observe(self,front,wrist,q,phase,tick,step=None):
        self.exposures.append((phase,tick,step))
        geometry = (np.zeros(2),np.zeros(3),.9)
        return SimpleNamespace(delta_xy_m=np.zeros(2),gap_m=0.,ready_prob=.75,red_visible_prob=.9,
               green_visible_prob=.9,attachment_local_m=PAD,attachment_valid=True,attachment_age=0,
               metrics={"red":geometry,"green":geometry})


def test_frozen_prefix_and_exact_release_clock_have_no_simulator_input():
    prefix,observer = Prefix(),Observer()
    student = policy.StackPolicy(prefix,observer,policy.LocalActor())
    position = np.array([[0.]*6,[.2,-.2,.4,1.,0.,.12]])
    def obs():
        return dict(joint_position=position.copy(),images={n:np.zeros((2,3,3),np.uint8) for n in student.required_cameras})
    np.testing.assert_array_equal(student.act(obs()),position)
    for i in range(9):
        o = obs()
        d = student.prepare(o)
        assert student.prepare(o) is d and d.tick == i
        vote = 1. if i>=6 else -1.
        position = student.act(o,action=[0,0,0,vote])
        assert student.release_started == (i==8)
    assert student.opened_by_vote and not student.forced_release
    assert prefix.n==2
    np.testing.assert_array_equal(student.last_action,[0.,0.,0.,1.])
    for _ in range(policy.OPEN_TICKS):
        position = student.act(obs())
    assert student.mode=="hold" and np.isclose(position[1,5],.65)
    assert student.last_action is None and student.diagnostics["neural_actions"]==9


class MeasuredAlignment(Observer):
    def __init__(self):
        self.red_visible = .95
        self.error = .012

    def observe(self, front, wrist, q, phase, tick, step=None):
        from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
        sense = super().observe(front, wrist, q, phase, tick, step)
        sense.attachment_local_m = pad_midpoint_in_gripper(q[5])
        sense.delta_xy_m = np.array([self.error, 0.])
        sense.base_delta_xy_m = sense.delta_xy_m.copy()
        sense.base_gap_m = sense.gap_m
        sense.red_visible_prob = self.red_visible
        sense.source = "two_wrists"
        return sense


def guarded_placement(vote=-1.):
    prefix, sensor = Prefix(), MeasuredAlignment()
    prefix.guarded_stages = True
    student = policy.StackPolicy(prefix, sensor, None)
    student.override = lambda decision: [0., 0., 0., vote]
    q = np.array([[0.]*6, [.2, -.2, .4, 1., 0., .12]])
    def advance():
        obs = dict(joint_position=q.copy(), images={name:0 for name in student.required_cameras})
        q[:] = student.act(obs)
    advance()
    return student, sensor, advance


def test_unseen_red_cannot_start_precision_or_open_the_jaw():
    student, sensor, advance = guarded_placement()
    sensor.red_visible = .01
    for _ in range(policy.CHECK_TICKS):
        advance()
    assert student.mode == "aborted" and student.diagnostics["control_failure"] == "carry_lost_before_placement"
    assert student.local_steps == 0 and not student.release_started


def test_release_uses_two_fresh_aligned_views_after_the_final_movement():
    student, sensor, advance = guarded_placement(vote=1.)
    sensor.error = .003
    for _ in range(policy.MIN_TICKS):
        advance()
    assert student.mode == "release_check" and not student.release_started
    sensor.error = .014
    sensor.red_visible = .1
    for _ in range(policy.CHECK_TICKS):
        advance()
    assert student.mode == "align" and not student.release_started
    sensor.error = .003
    sensor.red_visible = .95
    for _ in range(policy.VOTES + 1):
        advance()
    assert student.mode == "release_check"
    advance()
    assert student.opened_by_vote and student.release_started


def test_timeout_corrects_visible_offset_and_aborts_on_lost_evidence():
    student, sensor, advance = guarded_placement()
    for _ in range(policy.MAX_TICKS + policy.CHECK_TICKS):
        advance()
    assert student.mode == "recenter" and not student.release_started
    before = policy.point(student.current[policy.RIGHT], student.attachment)
    advance()
    delta = policy.point(student.current[policy.RIGHT], student.attachment) - before
    assert delta[0] < 0 and np.linalg.norm(delta) <= policy.STEP_M + 1e-4
    assert student.last_decision is None and student.last_action is None
    sensor.red_visible = .01
    advance()
    assert student.mode == "aborted" and student.diagnostics["control_failure"] == "alignment_unconfirmed"
    assert not student.forced_release and not student.release_started


def test_persistent_visible_offset_has_bounded_correction_and_never_opens():
    student, _, advance = guarded_placement()
    for _ in range(policy.MAX_TICKS + policy.CHECK_TICKS + policy.RECENTER_TICKS):
        advance()
    assert student.mode == "aborted" and not student.release_started
    assert student.recenter_ticks == policy.RECENTER_TICKS


def test_support_after_visual_correction_releases_while_holding_still():
    student, sensor, advance = guarded_placement()
    for _ in range(policy.MAX_TICKS + policy.CHECK_TICKS + 1):
        advance()
    sensor.error = .003
    for _ in range(2):
        advance()
    assert student.release_started and not student.forced_release and not student.opened_by_vote
    assert student.diagnostics["placement_guard"]["release_reason"] == "observed_after_correction"
