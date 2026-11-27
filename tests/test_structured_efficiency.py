"""Numerical and episode-boundary checks for the optimized training paths."""
import numpy as np
import pytest


@pytest.mark.parametrize("history", [1, 4])
def test_packed_replay_matches_individual_transitions_after_wraparound(history):
    torch = pytest.importorskip("torch")
    from embodied_project.strategies.control.recurrent import Frame
    from embodied_project.strategies.control.sac import ReplayBuffer as Reference, Transition
    from embodied_project.strategies.structured.replay import ReplayBuffer
    rng = np.random.default_rng(17)
    buffer = ReplayBuffer(5, history, (2, 2, 7), 15, 23, 6)
    reference = Reference(5)
    def frames(row):
        return tuple(Frame(torch.from_numpy(r[:28].reshape(2, 2, 7)), torch.from_numpy(r[28:])) for r in row)
    for count in (3, 7, 2):
        window = rng.normal(size=(count, history, 43)).astype(np.float32)
        following = rng.normal(size=(count, 43)).astype(np.float32)
        state, next_state = rng.normal(size=(2, count, 23)).astype(np.float32)
        actions = rng.normal(size=(count, 6)).astype(np.float32)
        reward = rng.normal(size=count).astype(np.float32)
        done = rng.random(count) < .5
        buffer.add(window, following, state, next_state, actions, reward, done)
        for i in range(count):
            after = np.concatenate((window[i, 1:], following[i:i+1]))
            reference.add(Transition(frames(window[i]), frames(after), state[i], next_state[i], actions[i],
                                     reward[i], done[i]))
        packed = buffer.unpack(buffer.sample(np.random.default_rng(2), 11, "cpu"))
        expected = reference.sample(np.random.default_rng(2), 11, "cpu")
        for actual, wanted in zip((*packed[0], *packed[1], *packed[2:]),
                                  (*expected[0], *expected[1], *expected[2:]), strict=True):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


def test_action_sampler_matches_reparameterized_normal_and_its_gradients():
    torch = pytest.importorskip("torch")
    from embodied_project.strategies.control.recurrent import sample_action
    mean = torch.tensor([[0.4, -1.3], [0.7, 2.0]], requires_grad=True)
    log_std = torch.tensor([[-3., 0.4], [-1., 0.8]], requires_grad=True)
    torch.manual_seed(64)
    action, logp = sample_action(mean, log_std)
    grad = torch.autograd.grad(action.sum()+logp.sum(), (mean, log_std))
    torch.manual_seed(64)
    dist = torch.distributions.Normal(mean, log_std.exp())
    raw = dist.rsample()
    expected = raw.tanh()
    jac = 2 * (np.log(2) - raw - torch.nn.functional.softplus(-2*raw))
    expected_logp = (dist.log_prob(raw)-jac).sum(-1)
    expected_grad = torch.autograd.grad(expected.sum()+expected_logp.sum(), (mean, log_std))
    torch.testing.assert_close(action, expected)
    torch.testing.assert_close(logp, expected_logp)
    for actual, wanted in zip(grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, wanted, atol=2e-5, rtol=2e-5)


def test_grouped_scenes_keep_order_across_a_partial_batch():
    pytest.importorskip("sapien")
    from embodied_project.training.registry import configure
    from embodied_project.strategies.control.contract import Contract
    from embodied_project.strategies.structured.rollouts import Workers
    c = Contract.nominal("lift")
    opts = configure({"trainer": "object_sac", "task": "lift", "parameters": {
        "initial_actor": "unused", "num_envs": 3, "physics_workers": 2, "episode_steps": 2}})[0]["parameters"]
    actions = np.arange(3*c.actions, dtype=np.float32).reshape(3, -1)/30
    with Workers(c, opts, 17) as workers:
        assert len(workers.reset()) == 3
        first, = workers.step(actions[:1])
        assert first[3] is None
        following = workers.step(actions)
        assert [result[3] is not None for result in following] == [True, False, False]
        for result, action in zip(following, actions, strict=True):
            np.testing.assert_array_equal(result[0].proprio[c.actions:2*c.actions], action)


def test_cuda_graph_uses_fresh_batches_and_exactly_one_update_per_call():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from embodied_project.strategies.control.contract import Contract
    from embodied_project.strategies.structured.actor import ObjectActor
    from embodied_project.strategies.structured.replay import ReplayBuffer
    from embodied_project.strategies.structured.updates import Learner
    contract = Contract.nominal("lift")
    actor = ObjectActor(contract).cuda()
    replay = ReplayBuffer(32, contract.history, (2, 2, 7), contract.proprio_size, 29, contract.actions)
    learner = Learner(actor, 29, dict(cuda_graphs=True, learning_rate=.0003, gamma=.99, tau=.005), replay)
    rows = torch.zeros(16, sum(replay.widths), device="cuda")
    for count in range(1, 8):
        rows[:, -2] = 1000 if count == 6 else 0
        loss = learner.update(rows)["critic_loss"]
        assert np.isfinite(loss)
        assert (loss > 1e5) == (count == 6)
        steps = learner.sac.policy_opt.state[next(actor.parameters())]["step"]
        assert steps.item() == count
    assert learner.graph is not None
