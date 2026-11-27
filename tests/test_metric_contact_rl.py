import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.strategies.metric_contact import FORMAT, evaluate, policy
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact import sac, sampler


@pytest.mark.parametrize("success", [True, False])
def test_metric_sampler_keeps_delayed_terminal_reward_and_real_cross_arm_bootstrap(monkeypatch, success):
    # Abrupt course horizon in a scripted segment before a possible new left-arm
    # contact. The finite course records failure, and an external stop would discard the episode.
    phases = [("right",6,0,4), ("right",7,0,2), None, ("left",1,0,2), ("left",4,0,4), ("left",4,1,4)]
    cube = SimpleNamespace(get_pose=lambda:SimpleNamespace(p=np.array([.1,.2,.015])))
    sim = SimpleNamespace(task_config=SimpleNamespace(cube_half_size_m=.015))

    class Physics:
        cubes = [cube, cube]
        tick = 0

        def step(self, _):
            self.tick += 1
            ended = self.tick == len(phases)
            return self.tick, float(ended and success), ended and success, ended and not success, {"success": ended and success}

    physics = Physics()

    class Planner:
        finished = False

        @property
        def motion_phase(self):
            return phases[physics.tick] if physics.tick < len(phases) else None

    class Controller:
        planner = Planner()
        diagnostics = {"neural_rgb_updates":2}
        last_action = np.zeros(6, np.float32)

        def prepare(self, obs):
            phase = self.planner.motion_phase
            if phase is None or phase[1] not in (1,6):
                return None
            return SimpleNamespace(window=np.full((4,48), obs, np.float32), arm=phase[0], phase=phase[1],
                                   nominal=np.zeros(6), skill="pick" if phase[1] == 1 else "place")

        def act(self, obs, action=None):
            return np.zeros((2,6))

    env = sampler.EpisodeSampler.__new__(sampler.EpisodeSampler)
    env.task, env.format, env.gamma, env.shaping_weight, env.residual = "sort", FORMAT, .5, .5, True
    env.stop_file, env.version, env.device, env.policy = None, 0, "cpu", Controller()
    env.actor = lambda w:torch.zeros(len(w),6)
    env.action_limits = policy.LOCAL_LIMITS
    env.env = SimpleNamespace(unwrapped=sim)
    env.reset = lambda seed: (None,physics,0,{})
    env.observation = lambda state, case: state
    monkeypatch.setattr(sampler, "geometric_potential", lambda physics:0.)
    rows, record = env.collect((0, {}, 131, 133, float("inf"), False))
    assert not record["censored"] and len(rows) == record["decisions"] == 2
    assert record["decisions_by_arm_skill"] == {"right:place":1,"left:pick":1}
    np.testing.assert_array_equal(rows[0][3], np.full((4,48),3))
    assert rows[0][4:] == (.5**3,3)
    assert rows[1][2] == pytest.approx(.5**2 if success else 0.)
    assert rows[1][4:] == (0.,3)
    assert record["course_limit_absorbed"] is (not success)


def test_metric_sac_anchors_only_verified_training_rows(tmp_path):
    meta = dict(format=FORMAT, task="stack", planner_sha256="p", vision_sha256="v", camera_stride=2)
    header = dict(meta, action_contract=FORMAT, action_limits_rad=policy.LOCAL_LIMITS.tolist())
    path = tmp_path/"features.npz"
    np.savez(path, metadata=json.dumps(header), windows=np.zeros((5,4,48)), actions=np.zeros((5,6)),
             val_windows=np.full((2,4,48),10), val_actions=np.ones((2,6)))
    w, a = sac.training_demos(path, "cpu", policy_meta=meta)
    assert len(w) == len(a) == 5 and not a.any()
    with pytest.raises(ValueError, match="sources or output limits"):
        sac.training_demos(path, "cpu", policy_meta=dict(meta, vision_sha256="other"))


def test_frozen_selection_uses_development_success_and_semantic_zero_control():
    records = [dict(label=label, stage="sac" if i>=2 else label, optimizer_updates=12*i)
               for i,label in enumerate(("bc","nominal","early","late"))]
    scores = {r["label"]: dict(mean_strength_success=.5, by_strength={"1.0":{"rate":.2}}) for r in records}
    assert evaluate.select(records, scores) == (records[0], records[2])
    scores["late"]["by_strength"]["1.0"]["rate"] = .6
    assert evaluate.select(records, scores) == (records[3],records[3])
    dev, strong, course = evaluate.split_seeds(9,7,100,4,200,4)
    assert {s%3 for s in dev} == {0,1,2} and all(s%3==2 for s in strong)
    assert not set(dev)&set(strong) and not set(strong)&set(course)
    with pytest.raises(ValueError,match="disjoint"):
        evaluate.split_seeds(9,7,11,4,200,4)


def test_explicit_schedule_change_restores_adam_moments_q_and_recorded_learning_rate(tmp_path):
    torch.set_num_threads(1)
    actor = policy.LocalActor()
    learner = sac.Learner(actor, 1e-4, .005, .01)
    rng = np.random.default_rng(18)
    w = torch.tensor(rng.normal(size=(4,4,48)), dtype=torch.float32)
    learner.update((w, torch.zeros(4,6), torch.ones(4), w, torch.zeros(4)))
    replay = sac.Replay(8)
    totals = dict.fromkeys(sac.COUNTERS,0)
    receipt = dict(file="actor.pt", artifact_sha256="source", weights_sha256=sac.actor_hash(actor))
    original = dict(learning_rate=1e-4, bc_weight=0., demo_cache_sha256=None, seed_start=100, seed_span=100)
    sac._save_training_state(tmp_path,original,receipt,learner,replay,{"replay":rng},set(),set(),.75,
                             totals,[],torch.device("cpu"))
    new = dict(original, learning_rate=3e-5, bc_weight=.2, demo_cache_sha256="demo")
    resumed = sac.Learner(deepcopy(actor), 3e-5, .005, .01, bc_weight=.2)
    args = (tmp_path/"training-state.json",new,"source",resumed,replay,{"replay":rng},torch.device("cpu"))
    with pytest.raises(ValueError,match="learning_rate"):
        sac._restore_training_state(*args)
    progress = sac._restore_training_state(*args, allow_schedule_change=True)
    assert progress[3] == .75 and progress[-1]["learning_rate"] == {"from":1e-4, "to":3e-5}
    for a,b in ((learner.q,resumed.q),(learner.target_q,resumed.target_q)):
        for x,y in zip(a.parameters(),b.parameters(),strict=True):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
    for a,b in ((learner.actor_opt,resumed.actor_opt),(learner.q_opt,resumed.q_opt),(learner.alpha_opt,resumed.alpha_opt)):
        assert all(group["lr"] == 3e-5 for group in b.param_groups)
        sa, sb = a.state_dict()["state"], b.state_dict()["state"]
        for key in sa:
            for field in ("step","exp_avg","exp_avg_sq"):
                torch.testing.assert_close(sa[key][field],sb[key][field],rtol=0,atol=0)


def test_screening_keeps_distinct_weights_per_branch_and_validates_frozen_selection(tmp_path):
    bc, nominal = tmp_path/"bc.pt", tmp_path/"nominal.pt"
    bc.write_bytes(b"frozen BC")
    nominal.write_bytes(b"zero")
    items = [("bc","bc",digest(bc),0), ("nominal","nominal",digest(nominal),0),
             ("run-1-early","sac","a",20), ("run-1-middle","sac","a",40),
             ("run-1-final","sac","b",60), ("run-2-final","sac","c",80)]
    records = [dict(label=n,stage=k,sha256=h,weights_sha256=h,optimizer_updates=u) for n,k,h,u in items]
    scores = {r["label"]:dict(mean_strength_success=.5,by_strength={"1.0":{"rate":.5}},weights_sha256=r["weights_sha256"])
              for r in records}
    scores["run-1-early"]["mean_strength_success"] = scores["run-1-middle"]["mean_strength_success"] = .75
    assert [r["label"] for r in evaluate.shortlist(records,scores,2)] == ["run-1-early","run-1-final","run-2-final"]
    log = tmp_path/"development.jsonl"
    log.write_text("paired rollout receipt\n", encoding="utf8")
    protocol = dict(task="stack",bundle_sha256="metric",candidates=records,development=[9,10,11],
                    previously_exposed_layouts=[0,1,2],development_only=True)
    (tmp_path/"protocol.json").write_text(json.dumps(protocol))
    (tmp_path/"development.json").write_text(json.dumps(dict(seeds=[9,10,11],episodes_sha256=digest(log),policies=scores)))
    winner, best = evaluate.select(records,scores)
    selection = tmp_path/"selection.json"
    selection.write_text(json.dumps({"selected":winner,"best_rl":best}))
    arguments = (tmp_path,bc,nominal,{"task":"stack","vision_sha256":"metric"})
    _, _, _, exposed, _, selected_rl = evaluate.development_source(*arguments)
    assert exposed == {0,1,2,9,10,11} and selected_rl["label"] == "run-1-early"
    selection.write_text(json.dumps({"selected":records[-1],"best_rl":best}))
    with pytest.raises(ValueError,match="ranking"):
        evaluate.development_source(*arguments)
