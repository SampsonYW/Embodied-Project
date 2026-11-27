import json
import math

import numpy as np
import pytest
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact import local_policy, sac


def test_unbounded_sac_resume_matches_uninterrupted_learning_after_wrapped_replay_and_reused_layouts(tmp_path, monkeypatch):
    vision = tmp_path/"vision.test"
    vision.write_bytes(b"same detector")
    planner = tmp_path/"configs/policies/lift.json"
    planner.parent.mkdir(parents=True)
    planner.write_text("{}",encoding="utf-8")
    start = tmp_path/"bc.pt"
    local_policy.save_actor(start,local_policy.LocalActor(),task="lift",vision=vision.name,
        vision_sha256=digest(vision),planner_sha256=digest(planner),stage="bc")
    clock = [100.]
    monkeypatch.setattr(sac,"monotonic",lambda: clock[0])
    segments = iter((6,2,4))

    class PhysicsFixture:
        def __init__(self, workers, root, meta, device, gamma, noise, shaping_weight, stop_file):
            self.left, self.stop = next(segments), stop_file

        def collect(self, job):
            version, weights, seed, action_seed, deadline, stochastic = job
            assert math.isinf(deadline) and stochastic
            # The transition stream depends on both restored RNG streams and the deployed worker weights.
            base = float(weights["mean.bias"][0])
            rng = np.random.default_rng([seed,action_seed])
            rows = []
            for i in range(5):
                window, following = rng.normal(size=(2,4,48))
                action = np.tanh(rng.normal(size=6)+base)
                rows.append((window,action,float(action[0]+.3),following,.99 if i<4 else 0.,1))
            self.left -= 1
            clock[0] += 11.
            if not self.left:
                self.stop.touch()
            return [(rows,dict(seed=seed, steps=7,decisions=5,partial=False,success=bool(seed%2),
                               actor_version=version,action_seed=action_seed))]

        def close(self):
            pass

    monkeypatch.setattr(sac,"Collectors",PhysicsFixture)
    opts = dict(seconds=None,workers=1,device="cpu",batch_size=2,warmup=2,replay_capacity=7,
                updates_per_decision=.35,seed_start=99,seed_span=3,checkpoint_interval_seconds=10,
                save_training_state=True)
    def run(actor, folder, **kw):
        return json.loads(sac.train(tmp_path,actor,tmp_path/folder,**(opts|kw)).read_bytes())
    def state(folder):
        directory = tmp_path/folder
        manifest = json.loads((directory/"training-state.json").read_bytes())
        path = directory/manifest["file"]
        assert digest(path) == manifest["sha256"]
        return torch.load(path,map_location="cpu",weights_only=True)
    def equal(a,b):
        if torch.is_tensor(a):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        elif isinstance(a,dict):
            assert a.keys() == b.keys()
            for key in a:
                equal(a[key],b[key])
        elif isinstance(a,(tuple,list)):
            assert len(a)==len(b)
            for x,y in zip(a,b,strict=True):
                equal(x,y)
        else:
            assert a==b

    uninterrupted = run(start,"full")
    first = run(start,"first")
    alias = tmp_path/"first/training-state.pt"
    parent = tmp_path/"first/actor-final.pt"
    saved = state("first")
    assert saved["update_credit"] >= 1
    assert len(list((tmp_path/"first").glob("training-state-[01].pt")))==2
    assert first["checkpoints"]["interval-0001"]["optimizer_updates"]>0
    resumed = run(parent,"resume",resume_training_state=alias)
    assert uninterrupted["lifetime"] == resumed["lifetime"]
    assert resumed["episodes"]==4 and resumed["lifetime"]["episodes"]==6
    assert resumed["lifetime_scheduled_unique_layouts"]==3 and resumed["lifetime_repeated_draws"]==3
    assert uninterrupted["checkpoints"]["final"]["weights_sha256"] == resumed["checkpoints"]["final"]["weights_sha256"]
    a,b = state("full"),state("resume")
    for key in ("critic","target_critic","actor_optimizer","critic_optimizer","alpha_optimizer","log_alpha",
                "replay","replay_cursor","replay_size","cpu_rng","numpy_rng","update_credit","totals","recent_success",
                "sampled_layouts","completed_layouts"):
        equal(a[key],b[key])
    with pytest.raises(ValueError,match="final actor checkpoint"):
        run(start,"wrong-actor",resume_training_state=alias)
    with pytest.raises(ValueError,match="gamma"):
        run(parent,"wrong-contract",resume_training_state=alias,gamma=.95)
