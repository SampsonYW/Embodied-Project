import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_stack import evaluate, policy
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import write_json


@pytest.fixture
def runs(tmp_path):
    actor = policy.LocalActor()
    sources = dict(prefix="prefix.pt", prefix_sha256="prefix", vision="vision.json", vision_sha256="vision")

    def checkpoint(path, stage, bias, updates):
        with torch.no_grad():
            actor.mean.bias[0] = bias
        policy.save_actor(path, actor, stage=stage, **sources)
        return dict(file=path.name, artifact_sha256=digest(path), weights_sha256=actor_hash(actor),
                    lifetime=dict(optimizer_updates=updates, environment_steps=updates * 12))

    checkpoint(tmp_path/"zero.pt", "metric_stack_zero", 0., 0)
    bc = tmp_path/"bc.pt"
    checkpoint(bc, "metric_stack_physical_bc", .1, 0)
    for stage in ("outcome_rloo", "sac"):
        folder = tmp_path/stage
        folder.mkdir()
        config = dict(source_bc_sha256=digest(bc), action_contract=policy.FORMAT, prefix_sha256="prefix",
                      vision_sha256="vision", alignment_sha256=None, feedback={}, seed_start=5000, seed_span=120)
        if stage == "outcome_rloo":
            config["algorithm"] = stage
        else:
            config["stage"] = stage  # Existing SAC receipts predate the algorithm field.
        write_json(folder/"config.json", config)
        records = {name:checkpoint(folder/f"{name}.pt", stage, bias, updates) for name,bias,updates in (
            ("initial", .1, 0), ("unchanged", .1, 3), ("middle", .4, 5), ("final", .6, 10))}
        write_json(folder/"summary.json", {"checkpoints":records})
    return bc


def test_outcome_and_legacy_sac_receipts_keep_the_training_stage(runs):
    bc = runs
    _, meta = policy.load_actor(bc)
    root = bc.parent
    rloo, domain = evaluate.frozen_run(root/"outcome_rloo", bc, meta, set(), 1)
    sac, _ = evaluate.frozen_run(root/"sac", bc, meta, {"middle", "final"}, 2)
    assert domain == (5000,120)
    assert [(r["label"],r["stage"],r["updates"],r["environment_steps"]) for r in rloo] == [
        ("outcome_rloo1-middle","outcome_rloo",5,60), ("outcome_rloo1-final","outcome_rloo",10,120)]
    assert [(r["label"],r["stage"]) for r in sac] == [("rl2-middle","sac"),("rl2-final","sac")]

    folder = root/"outcome_rloo"
    summary = folder/"summary.json"
    middle = json.loads(summary.read_bytes())["checkpoints"]["middle"]
    summary.unlink()
    (folder/"metrics.jsonl").write_bytes(
        (json.dumps(dict(checkpoint="middle",checkpoint_artifact=middle)) + "\n").encode() + b'{"checkpoint":')
    assert evaluate.frozen_run(folder, bc, meta, {"middle"}, 1)[0] == rloo[:1]
    with pytest.raises(ValueError, match="unpublished"):
        evaluate.frozen_run(folder, bc, meta, {"final"}, 1)

    cfg = json.loads((folder/"config.json").read_bytes())
    write_json(folder/"config.json", dict(cfg,algorithm="sac"))
    with pytest.raises(ValueError, match="training stage differs"):
        evaluate.frozen_run(folder, bc, meta, {"middle"}, 1)
    write_json(folder/"config.json", dict(cfg,algorithm="unknown"))
    with pytest.raises(ValueError, match="algorithm"):
        evaluate.frozen_run(folder, bc, meta, {"middle"}, 1)


def test_cli_screens_shortlists_and_blind_tests_frozen_outcome_actors(runs, monkeypatch):
    bc, root = runs, runs.parent
    calls = []
    reported = []

    class World:
        def __init__(self, *_):
            self.device = torch.device("cpu")
            self.actor = policy.LocalActor()
            self.used = False
            self.env = SimpleNamespace(close=lambda: None)
            self.feedback, self.retry_monitor_sha256 = {}, None

        def collect_audit(self, job, candidate, recording, **_):
            assert not self.used
            self.used = True
            _, parameters, seed, _, _, stochastic = job
            assert not stochastic
            stage = candidate["stage"]
            assert isinstance(self.actor, policy.OutcomeActor) == (stage == "outcome_rloo")
            self.actor.load_state_dict({k:torch.from_numpy(v) for k,v in parameters.items()})
            with torch.inference_mode():
                action = self.actor(torch.zeros(1, policy.HISTORY, policy.FRAME_SIZE))[0]
            if stage == "outcome_rloo":
                assert action[3].item() in (-1., 1.)
            success = self.actor.mean.bias[0].item() > .5
            calls.append((seed, stage, recording is not None))
            return [None], dict(seed=seed, strength=evaluate.STRENGTHS[seed%3], success=success,
                partial=False, stochastic=False, decisions=1, final_supported=success, final_stable=True,
                final_robot_contact=False, release_by_vote=False, forced_release=False, lift_handoff=None,
                first_refinement=None, condition={"sha256":str(seed),"cubes":[seed],"joints":[0.]},
                prefix={"commands":[np.zeros(6)],"snapshot":None})

    @contextmanager
    def strong_report(*_, **kwargs):
        yield reported.append, root/"stop.request"

    monkeypatch.setattr(evaluate, "StackSampler", World)
    monkeypatch.setattr(evaluate, "excluded_layouts", lambda *_: (set(),set(),{}))
    monkeypatch.setattr(evaluate, "strong_report", strong_report)
    common = ["--root",str(root),"--bc",str(bc),"--no-original-prefix","--workers","1","--device","cpu"]
    screen, ranked, blind = root/"screen", root/"ranked", root/"blind"
    evaluate.main(common + ["--run",str(root/"outcome_rloo"),"--run",str(root/"sac"),"--checkpoint","middle,final",
                            "--dev-first","3000","--dev-count","3","--development-only","--output",str(screen)])
    result = json.loads((screen/"development.json").read_bytes())
    protocol = json.loads((screen/"protocol.json").read_bytes())
    assert not protocol["dev_strong_only"] and protocol["development"] == [3000,3001,3002]
    assert result["policies"]["outcome_rloo1-final"]["stage"] == "outcome_rloo"
    assert result["policies"]["rl2-final"]["stage"] == "sac"
    # The two trainers published identical tensor values and different executable vote heads.
    assert sum(stage == "sac" for _,stage,_ in calls) == 6
    assert sum(stage == "outcome_rloo" for _,stage,_ in calls) == 6

    evaluate.main(common + ["--shortlist",str(screen),"--shortlist-top","1","--dev-first","3012","--dev-count","3",
                            "--dev-strong-only","--development-only","--output",str(ranked)])
    protocol = json.loads((ranked/"protocol.json").read_bytes())
    assert protocol["dev_strong_only"] and protocol["development"] == [3014,3017,3020]
    selected = json.loads((ranked/"selection.json").read_bytes())["best_rl"]
    assert selected["stage"] == "outcome_rloo" and selected["updates"] == 10
    assert isinstance(policy.load_actor(ranked/"best-rl.pt")[0], policy.OutcomeActor)
    assert selected["environment_steps"] == 120
    with pytest.raises(ValueError, match="overlap"):
        evaluate.main(common + ["--final-from",str(ranked),"--strong-first","3017","--strong-count","2",
                                "--output",str(root/"reused")])

    evaluate.main(common + ["--final-from",str(ranked),"--strong-first","4001","--strong-count","2",
                            "--course-count","0","--output",str(blind)])
    protocol = json.loads((blind/"protocol.json").read_bytes())
    assert protocol["development"] == [] and protocol["independent_strong"] == [4001,4004]
    assert protocol["dev_strong_only"]
    assert set(protocol["previously_exposed_layouts"]) == {3000,3001,3002,3014,3017,3020}
    assert protocol["frozen_best_rl"]["stage"] == "outcome_rloo"
    result = json.loads((blind/"final-strong.json").read_bytes())["policies"]["best_rl"]
    assert result["stage"] == "outcome_rloo" and result["overall"]["successes"] == 2
    assert [r["seed"] for r in reported] == [4001,4004]
    assert all(r["matched_prefix"]["matched"] for r in reported)
    assert all(stage == "outcome_rloo" for _,stage,recorded in calls if recorded)
