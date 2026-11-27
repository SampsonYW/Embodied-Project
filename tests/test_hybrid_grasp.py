import json

import numpy as np
import pytest


def test_residual_search_uses_all_directions_and_scales_weak_evidence():
    from embodied_project.strategies.hybrid.search import propose

    weights = np.zeros(2, dtype=np.float32)
    directions = np.eye(2, dtype=np.float32)
    returns = np.array([[[1., 1.], [0., 0.]], [[0., 0.], [1., 1.]]])
    step, norm = propose(weights, directions, returns, .1, .45)
    weak, _ = propose(weights, directions, returns * .001, .1, .45)
    assert step[0] > 0 and step[1] < 0
    np.testing.assert_allclose(weak, .001 * step, rtol=1e-6)
    _, limited = propose(weights, directions, returns, 10., .45)
    assert norm < limited and limited == pytest.approx(.45)


def test_residual_search_pairs_stratified_layouts_and_keeps_successful_checkpoint():
    from embodied_project.strategies.hybrid.search import improves, layout_batches

    batches = layout_batches(np.random.default_rng(3), 4, 4, 1, [100002, 100003])
    assert {batch[0] for batch in batches} == {100002}
    assert len({seed for batch in batches for seed in batch}) == 13
    assert all({seed % 3 for seed in batch[1:]} == {0, 1, 2} for batch in batches)
    old = [dict(seed=11, success=True, **{"return": 4.}), dict(seed=12, success=False, **{"return": 0.})]
    dropout = [dict(row, success=False, **{"return": 8.}) for row in old]
    swapped = [dict(row, success=not row["success"], **{"return": 8.}) for row in old]
    assert not improves(old, dropout) and not improves(old, swapped)
    assert improves(old, [dict(row, success=True) for row in old])
    with pytest.raises(ValueError, match="Unmatched"):
        improves(old, old[::-1])


def test_hybrid_trainer_publishes_kept_weights_and_separates_validation_steps(tmp_path, monkeypatch):
    from embodied_project.strategies.hybrid import training
    from embodied_project.training.runner import run_training

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/plugins.yaml").write_text(
        "trainers:\n  hybrid_grasp_rl: embodied_project.strategies.hybrid.plugin:trainer\n", encoding="utf-8")
    monkeypatch.setattr(training, "pin_sources", lambda *args: {})

    def proposal(weights, *args):
        result = weights.copy()
        result[0, 0, 0] += 1.
        return result, 1.

    def rollout(job):
        weights, seed = job[-2:]
        value = int(weights[0, 0, 0])
        success = seed >= 904200 and value == 1
        return {"seed": seed, "steps": 3, "success": success, "return": float(value + 4 * success)}

    monkeypatch.setattr(training, "propose", proposal)
    monkeypatch.setattr(training, "run_case", rollout)
    options = dict(vision="vision.pt", imitation="prior.pt", iterations=2, directions=2, layouts=2,
                   validation_layouts=3, rollout_workers=1)
    out = run_training(dict(task="stack", trainer="hybrid_grasp_rl", parameters=options),
                       output_dir=tmp_path / "out", root=tmp_path)
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_bytes().splitlines()]
    assert [row["step"] for row in metrics] == [0, 24, 48]
    assert [row["metrics"]["retained_successes"] for row in metrics] == [0, 3, 3]
    assert [row["metrics"]["validation_successes"] for row in metrics] == [0, 3, 0]
    assert [row["metrics"]["accepted_updates"] for row in metrics] == [0, 1, 1]
    assert metrics[-1]["metrics"]["validation_steps"] == 27
    assert (out / "candidate.json").read_bytes() == (out / "checkpoints/proposal-001.json").read_bytes()


def test_local_grasp_preserves_the_plan_and_only_changes_the_active_arm():
    torch = pytest.importorskip("torch")
    from embodied_project.conventions import ARM_INDEX
    from embodied_project.strategies.control.contract import Contract
    from embodied_project.strategies.hybrid.policy import HybridPolicy, LIMITS_RAD, WEIGHT_SHAPE

    class Planner:
        required_cameras = ()
        def reset(self):
            self.diagnostics = {}
            self.motion_phase = None
            self.retries = []
        def __call__(self, observation):
            return observation["joint_position"].copy()
        def retry_grasp(self, arm):
            self.retries.append(arm)

    class Detector:
        def measure(self, rgb):
            return np.zeros((len(rgb), 2, 7), dtype=np.float32)

    class Prior(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(12))
            self.contract = Contract.nominal("sort")
        def forward(self, objects, proprio):
            return self.bias[None]

    q = np.zeros((2, 6), dtype=np.float32)
    cfg = np.zeros(WEIGHT_SHAPE, dtype=np.float32)
    planner, prior = Planner(), Prior()
    policy = HybridPolicy(planner, Detector(), prior, cfg)
    obs = {"joint_position":q, "images":{}}
    planner.motion_phase = ("left", 2, 0, 12)
    assert policy.required_cameras == ()
    np.testing.assert_array_equal(policy(obs), q)
    cfg[:, :, 0] = 2.
    policy = HybridPolicy(planner, Detector(), prior, cfg)
    np.testing.assert_array_equal(policy(obs), q)
    planner.motion_phase = ("left", 3, 11, 12)
    assert policy.required_cameras == prior.contract.layout.cameras
    obs["images"] = {k:np.zeros((96, 128, 3), dtype=np.uint8) for k in policy.required_cameras}
    action = policy(obs)
    np.testing.assert_array_equal(action[ARM_INDEX["right"]], q[ARM_INDEX["right"]])
    assert np.all(np.abs(action[ARM_INDEX["left"]]) <= LIMITS_RAD)
    assert np.any(action[ARM_INDEX["left"]] != 0)
    policy(obs)
    assert planner.retries == ["left"]
    policy.reset()
    assert not planner.retries and policy.required_cameras == ()


def test_paired_suite_uses_the_same_actuator_draw_for_different_controllers(tmp_path):
    from embodied_project.evaluation.runner import run_suite
    draws = []
    for controller in ("hold", "scripted"):
        job = dict(task="lift", controller=controller, seeds=[981], recording="trajectory", max_steps=1,
                   cases=[{"name":"baseline"}], actuation_group="paired-comparison")
        directory = run_suite({"jobs":[job]}, output_dir=tmp_path/controller)
        record = json.loads((directory/"episodes.jsonl").read_bytes())
        assert record["status"] == "failure"
        draws.append(record["actuation"]["seed"])
    assert draws[0] == draws[1]
