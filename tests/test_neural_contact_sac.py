import numpy as np
import torch
from torch import nn

from embodied_project.strategies.neural_contact.model import FRAME_SIZE, HISTORY, ContactActor
from embodied_project.strategies.neural_contact.sac import Learner, Replay, soft_target
from embodied_project.strategies.neural_contact.sampler import Decisions


def test_macro_rewards_skip_planner_actions_preserve_real_windows_and_timeout_bootstrap():
    d = Decisions(.5)
    first = np.full((HISTORY, FRAME_SIZE), 1., np.float32)
    second = np.full_like(first, 7.)  # New skill, new RGB and history after the planner transfer.
    end = np.full_like(first, 9.)
    a, b = np.ones(6), -np.ones(6)
    d.step(80.)  # No neural action yet.
    d.start(first, a)
    for reward in (1., 2., 4.):
        d.step(reward)
    d.start(second, b)
    d.step(5.)
    d.close(end, bootstrap=True)  # Time limit with a real final decision observation.
    assert len(d.rows) == 2
    assert d.rows[0][2] == 3. and d.rows[0][4:] == (.125, 3)
    assert d.rows[1][2] == 5. and d.rows[1][4:] == (.5, 1)
    np.testing.assert_array_equal(d.rows[0][3], second)
    np.testing.assert_array_equal(d.rows[1][3], end)
    np.testing.assert_array_equal(d.rows[1][1], b)
    d.start(first, a)
    d.step(1.)
    d.close(None, bootstrap=False)  # Physical success or exhausted policy.
    assert d.rows[-1][4] == 0.
    d.start(first, a)
    d.step(1.)
    d.close(None, bootstrap=True)  # Censor an interrupted planner gap.
    assert len(d.rows) == 3 and d.censored == 1


def test_sac_bootstraps_from_lower_target_q_with_duration_discount():
    result = soft_target(torch.tensor([1., 3.]), torch.tensor([.125, 0.]),
                         (torch.tensor([2., 8.]), torch.tensor([4., 2.])), torch.tensor([-1., -2.]), .2)
    torch.testing.assert_close(result, torch.tensor([1.275, 3.]))


def test_sac_updates_whole_actor_and_both_critics_from_replayed_neural_commands():
    torch.set_num_threads(1)
    torch.manual_seed(8)
    rng = np.random.default_rng(9)
    rows = []
    for i in range(16):
        w, nxt = rng.normal(size=(2,HISTORY,FRAME_SIZE)).astype(np.float32)
        a = rng.uniform(-1,1,6).astype(np.float32)
        rows.append((w, a, float(a[0]), nxt, .99 if i%2 else 0., 1))
    replay = Replay(11)
    replay.add(rows)
    assert replay.size == 11
    actor = ContactActor()
    learner = Learner(actor, 1e-3, .01, .02)
    initial = {name: x.clone() for name,x in actor.state_dict().items()}
    qs = {name: x.clone() for name,x in learner.q.state_dict().items()}
    batch = replay.sample(rng, 8, "cpu")
    values = learner.update(batch)
    assert torch.isfinite(values).all() and values[-2:].min() > 0.
    for k, x in actor.state_dict().items():
        assert not torch.equal(x, initial[k]), k
    for k, x in learner.q.state_dict().items():
        assert not torch.equal(x, qs[k]), k
        torch.testing.assert_close(learner.target_q.state_dict()[k], .99*qs[k]+.01*x, rtol=1e-5, atol=1e-7)


def test_sac_moves_the_mean_action_towards_either_known_reward_direction():
    class ExactQ(nn.Module):
        def __init__(self, sign):
            super().__init__()
            self.slopes = nn.Parameter(torch.full((2,), float(sign)))

        def forward(self, state, action):
            return self.slopes[0]*action[:,0], self.slopes[1]*action[:,0]

    torch.set_num_threads(1)
    for sign in (-1, 1):
        torch.manual_seed(701)
        actor = ContactActor()
        learner = Learner(actor, 5e-4, .01, .0001)
        learner.q, learner.target_q = ExactQ(sign), ExactQ(sign).requires_grad_(False)
        learner.q_opt = torch.optim.Adam(learner.q.parameters(), lr=1e-4)
        windows = torch.randn(32,HISTORY,FRAME_SIZE)
        actions = 2*torch.rand(32,6)-1
        reward = sign*actions[:,0]
        before = float(actor(windows)[:,0].detach().mean())
        for _ in range(3):
            learner.update((windows, actions, reward, windows, torch.zeros_like(reward)))
        after = float(actor(windows)[:,0].detach().mean())
        assert sign*(after-before) > .05
