from types import SimpleNamespace

import numpy as np
import pytest

import embodied_project.training.imitation.contact as imitation
import embodied_project.policy.contact.policy as policy


def test_metric_window_uses_the_current_q_for_camera_updates_and_resets_at_closure():
    class Planner:
        def reset(self):
            self.index = 0
            self.target = np.full(6, .3, dtype=np.float32)
            self.diagnostics = {}

        required_cameras = ()

        @property
        def motion_phase(self):
            return ("right", (1, 1, 2)[self.index], (0, 1, 0)[self.index], 2)

        def __call__(self, obs):
            self.index += 1
            return np.full_like(obs["joint_position"], .2)

    samples = []

    def sense(front, wrist, q, arm):
        samples.append((float(front[0,0,0]), float(wrist[0,0,0]), q.copy(), arm))
        return {"red": (np.array([.10,-.05]), np.array([.02,.01,-.03]), .5)}

    student = policy.MetricPolicy(Planner(), SimpleNamespace(measure=sense), policy.LocalActor(), "lift", 2)
    for i in range(3):
        q = np.full((2,6), .1*i, dtype=np.float32)
        views = {c: np.full((2,2,3), i, dtype=np.uint8) for c in student.required_cameras}
        obs = dict(joint_position=q, images=views)
        decision = student.prepare(obs)
        assert student.prepare(obs) is decision
        f = decision.window[-1]
        np.testing.assert_allclose(f[:6], [.4,-.2,.1,.05,-.15,.5], atol=1e-6)
        np.testing.assert_array_equal(f[12:14], [1,0])
        np.testing.assert_allclose(f[14:20], q[1]/np.pi)
        assert f[47] == 1
        if i in (0,2):
            np.testing.assert_array_equal(decision.window, np.repeat(f[None],4,axis=0))
            np.testing.assert_array_equal(f[32:38], np.zeros(6))
        np.testing.assert_array_equal(student.act(obs), np.full_like(q,.2))
    assert [s[0] for s in samples] == [0.,2.]
    assert [s[3] for s in samples] == ["right","right"]
    np.testing.assert_allclose(samples[-1][2], np.full(6,.2))


def test_masked_real_features_have_no_fictional_nominal_and_use_equal_trajectory_weights():
    q = np.ones(6, dtype=np.float32)*.3
    f = policy.frame({}, q, None, None, q-.1, "sort", "left", 6, 5)
    np.testing.assert_array_equal(f[20:32], np.zeros(12))
    assert f[47] == 0
    assert f[42] == 1
    assert f[46] == pytest.approx(.1)
    weights = imitation.balanced_weights(dict(arm=np.array([1]*5), phase=np.array([1,1,1,1,2]),
                                              seed=np.array([10,10,10,11,12])))
    np.testing.assert_allclose([weights[:3].sum(), weights[3], weights[4]], [.25,.25,.5])
