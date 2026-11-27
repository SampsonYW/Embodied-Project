from types import SimpleNamespace

import numpy as np
import torch

from embodied_project.strategies.metric_stack import collect, policy
from embodied_project.strategies.tabletop.prior import PAD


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
