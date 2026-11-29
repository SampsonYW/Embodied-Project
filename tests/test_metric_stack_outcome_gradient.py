from math import atanh, log, pi
import unittest

import torch
from torch import nn

from embodied_project.strategies.metric_stack import outcome_gradient as pg
from embodied_project.strategies.metric_stack import policy


class FixedDistribution(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor([.15, -.2, .5, .8], dtype=torch.float64))
        self.log_std = nn.Parameter(torch.tensor([-.4, .2, -.1, .6], dtype=torch.float64))

    def distribution(self, windows):
        return self.mean.expand(len(windows), -1), self.log_std.expand(len(windows), -1)


def windows(count):
    return torch.zeros(count, policy.HISTORY, policy.FRAME_SIZE)


class StackOutcomeGradientTests(unittest.TestCase):
    def test_draw_replays_from_generator_and_stores_fixed_latent_and_binary_vote(self):
        actor = FixedDistribution()
        obs = windows(128)
        before_rng = torch.get_rng_state()
        sampled = pg.draw_action(actor, obs, torch.Generator().manual_seed(71))
        for actual, repeated in zip(sampled, pg.draw_action(actor, obs, torch.Generator().manual_seed(71))):
            torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        executed, latent, vote, logp = sampled
        self.assertEqual(executed.shape, (128, 4))
        self.assertEqual(latent.shape, (128, 3))
        self.assertEqual(vote.shape, (128,))
        self.assertEqual(logp.shape, (128,))
        self.assertTrue(all(not data.requires_grad for data in (executed, latent, vote)))
        torch.testing.assert_close(executed[:, :3], policy.project_cube(latent.tanh())[0])
        self.assertTrue((executed[:, :3].norm(dim=-1) <= 1).all())
        self.assertEqual(set(vote.tolist()), {0., 1.})
        torch.testing.assert_close(executed[:, 3], 2 * vote - 1)
        self.assertTrue(torch.equal(executed[:, 3] > policy.SCHEMA["release_threshold"], vote.bool()))
        torch.testing.assert_close(logp, pg.log_probability(actor, obs, latent, vote))

        mean_grad, scale_grad = torch.autograd.grad(logp.sum(), (actor.mean, actor.log_std))
        expected_motion_grad = ((latent - actor.mean[:3]) / actor.log_std[:3].exp().square()).sum(0)
        torch.testing.assert_close(mean_grad[:3], expected_motion_grad)
        self.assertEqual(scale_grad[3].item(), 0.)

    def test_bernoulli_mode_agrees_with_the_bc_executor_threshold(self):
        actor = policy.LocalActor()
        obs = windows(1)
        threshold = policy.SCHEMA["release_threshold"]
        for offset in (-.25, 0., .25):
            with torch.no_grad():
                actor.mean.bias[3] = atanh(threshold) + offset
                hold = pg.log_probability(actor, obs, torch.zeros(1, 3), torch.zeros(1))
                release = pg.log_probability(actor, obs, torch.zeros(1, 3), torch.ones(1))
                torch.testing.assert_close(release - hold, torch.tensor([2 * offset]))
                self.assertEqual((release > hold).item(), (actor(obs)[:, 3] > threshold).item())

    def test_leave_one_out_is_binary_and_layout_local(self):
        outcomes = [[1, 0, 0], [0, 1, 1], [0, 0, 0], [1, 1, 1]]
        expected = torch.tensor([[1, -.5, -.5], [-1, .5, .5], [0, 0, 0], [0, 0, 0]])
        torch.testing.assert_close(pg.leave_one_out(outcomes), expected)
        torch.testing.assert_close(pg.leave_one_out([False, True]), torch.tensor([-1., 1.]))
        for invalid in ([1], [1, .5], [0, float("nan")]):
            with self.assertRaises(ValueError):
                pg.leave_one_out(invalid)

    def test_score_sums_varying_decisions_and_counts_a_zero_decision_episode(self):
        actor = FixedDistribution()
        obs = windows(4)
        latent = torch.tensor([[.3, .6, -.2], [.1, -.4, .9], [-.6, .7, .4], [.7, -.3, .1]],
                              dtype=torch.float64, requires_grad=True)
        vote = torch.tensor([1., 0., 0., 1.], dtype=torch.float64, requires_grad=True)
        # Four decisions come from three episodes, of lengths three, one and zero.
        advantage = pg.leave_one_out([1, 0, 0])[[0, 0, 0, 1]].double().requires_grad_()
        loss = pg.score_loss(actor, obs, latent, vote, advantage, episode_count=3)
        with torch.no_grad():
            std = actor.log_std[:3].exp()
            deviation = (latent - actor.mean[:3]) / std
            motion_score = (-deviation.square() / 2 - actor.log_std[:3] - log(2 * pi) / 2).sum(1)
            prob = torch.sigmoid(2 * (actor.mean[3] - atanh(.5)))
            vote_score = torch.where(vote.bool(), prob.log(), torch.log1p(-prob))
            torch.testing.assert_close(loss, -(advantage * (motion_score + vote_score)).sum() / 3)
            weight = -advantage[:, None] / 3
            expected_mean = torch.cat(((weight * deviation / std).sum(0),
                                       (weight[:, 0] * 2 * (vote - prob)).sum().reshape(1)))
            expected_std = torch.cat(((weight * (deviation.square() - 1)).sum(0), std.new_zeros(1)))
        loss.backward()
        torch.testing.assert_close(actor.mean.grad, expected_mean)
        torch.testing.assert_close(actor.log_std.grad, expected_std)
        self.assertIsNone(latent.grad)
        self.assertIsNone(vote.grad)
        self.assertIsNone(advantage.grad)

    def test_exact_expected_gradient_of_a_one_step_success_event(self):
        # In this tiny environment, releasing wins the entire episode. Enumerate
        # all independent pairs to compare the estimator to d P(release)/d mean.
        actor = FixedDistribution()
        obs = windows(2)
        latent = actor.mean[:3].detach().expand(2, -1)
        prob = torch.sigmoid(2 * (actor.mean[3].detach() - atanh(.5)))
        expected_loss = 0.
        for outcomes in ((0, 0), (0, 1), (1, 0), (1, 1)):
            vote = torch.tensor(outcomes, dtype=torch.float64)
            pair_probability = torch.where(vote.bool(), prob, 1 - prob).prod()
            expected_loss += pair_probability * pg.score_loss(actor, obs, latent, vote, pg.leave_one_out(vote), 2)
        derivative, = torch.autograd.grad(expected_loss, actor.mean)
        torch.testing.assert_close(derivative[:3], torch.zeros_like(derivative[:3]))
        torch.testing.assert_close(-derivative[3], 2 * prob * (1 - prob))

    def test_tied_groups_and_empty_episodes_have_zero_gradient(self):
        actor = policy.LocalActor()
        for results, counts in (([1, 1], [1, 2]), ([0, 0], [0, 0])):
            with torch.inference_mode():
                obs = windows(sum(counts))
                _, latent, vote, _ = pg.draw_action(actor, obs, torch.Generator().manual_seed(89))
                advantage = pg.leave_one_out(results).repeat_interleave(torch.tensor(counts))
            loss = pg.score_loss(actor, obs, latent, vote, advantage, episode_count=2)
            self.assertEqual(loss.item(), 0.)
            actor.zero_grad(set_to_none=True)
            loss.backward()
            self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for p in actor.parameters()))

    def test_invalid_batches_cannot_broadcast_away_the_episode_weights(self):
        actor = FixedDistribution()
        obs = windows(2)
        latent, vote = torch.zeros(2, 3), torch.tensor([1., 0.])
        with self.assertRaises(ValueError):
            pg.score_loss(actor, obs, latent, vote, torch.zeros(2, 1), 2)
        with self.assertRaises(ValueError):
            pg.score_loss(actor, obs, latent, vote, torch.zeros(2), 0)
        with self.assertRaises(ValueError):
            pg.log_probability(actor, obs, latent, torch.tensor([-.1, 1.]))
        with self.assertRaises(ValueError):
            pg.log_probability(actor, obs, latent[0], vote)


if __name__ == "__main__":
    unittest.main()
