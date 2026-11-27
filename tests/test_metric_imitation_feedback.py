import json
from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.conventions import ARM_INDEX
from embodied_project.strategies.metric_contact import imitation, paired_imitation as paired, policy, teacher
from embodied_project.policy.artifacts import digest


def groups():
    result = {}
    for split, seed in (("train", 11), ("validation", 12)):
        q = np.zeros((2, 6), dtype=np.float32)
        action = np.zeros_like(q)
        action[:, -1] = .25
        issued = policy.decode_action(q, action)
        result[split] = dict(obs=np.zeros((2, 4, 48), np.float32), actions=action, nominal_rad=q, issued_rad=issued,
                             raw_delta_rad=issued-q, measured_rad=q, seed=np.array([seed, seed]),
                             phase=np.array([1, 2]), arm=np.full(2, ARM_INDEX["right"]))
    return result


def test_cache_legacy_and_different_feedback_cannot_silently_mix(tmp_path):
    base = dict(task="lift", action_contract=policy.FORMAT, vision_sha256="a"*64, camera_stride=2)
    path = tmp_path / "physical.npz"
    imitation.data_arrays(path, groups(), base)
    _, old = imitation.read_arrays(path, {"feedback": {}}, physical=True)
    assert old["feedback"] == {}
    options = imitation.feedback_contract("lift", ["verify_grasp"])
    with pytest.raises(ValueError, match="metadata"):
        imitation.read_arrays(path, options, physical=True)
    imitation.data_arrays(path, groups(), dict(base, **options))
    _, meta = imitation.read_arrays(path, options, physical=True)
    assert meta["retry_qualification"] == "only_last_physically_started_pick_attempt_v1"
    with pytest.raises(ValueError, match="metadata"):
        imitation.read_arrays(path, {"feedback": {}}, physical=True)


class RetryingStudent:
    task = "lift"
    diagnostics = {}
    required_cameras = ()

    def __init__(self):
        self.real_planner = SimpleNamespace(motion_phase=("right", 1, 0, 6))
        self.restart = SimpleNamespace(motion_phase=("right", 0, 0, 8))
        self.pending = self.retried = False

    @property
    def planner(self):
        return self.restart if self.pending else self.real_planner

    def prepare(self, obs):
        self.last_nominal = np.zeros((2, 6), np.float32)
        if self.pending:
            self.retried, self.pending = True, False
            return None
        return SimpleNamespace(arm="right", phase=1, nominal=self.last_nominal[1], measured=self.last_nominal[1],
                               window=np.full((4, 48), obs, dtype=np.float32))

    def act(self, obs, action=None):
        issued = self.last_nominal.copy()
        if action is not None:
            issued[1] = policy.decode_action(issued[1], action)
        return issued


@pytest.mark.parametrize("branch", ["expert", "nominal"])
def test_committed_retry_forgets_failed_frames_and_contact_evidence(monkeypatch, branch):
    class Expert:
        def __init__(self, source, task):
            self.source, self.certified = source, set()
        def bind(self, sim):
            self.sim = sim
        def reset_arm(self, arm):
            self.certified.discard(arm)
        def __call__(self, obs):
            return self.source.command.copy()
    monkeypatch.setattr(teacher, "PhysicalExpert", Expert)
    student = RetryingStudent()
    rollout = teacher.Rollout(student) if branch == "expert" else paired.NominalRollout(student, 99)
    if branch == "expert":
        rollout.expert.bind(object())
        cert = rollout.expert.certified
    else:
        cert = rollout.certified
    rollout(1)
    cert.add("right")
    student.pending = True
    # A pending monitor that terminates before the next command still has its original attempt.
    assert len(rollout.rows) == 1 and rollout.discarded == 0
    assert rollout.planner.motion_phase[1] == 0
    rollout(2)
    assert (rollout.expert.certified if branch == "expert" else rollout.certified) == set()
    assert rollout.rows == [] and rollout.discarded == 1
    rollout(3)
    assert len(rollout.rows) == 1
    np.testing.assert_array_equal(rollout.rows[0][2 if branch == "expert" else 0], np.full((4, 48), 3))


def test_physical_cache_feedback_saved_to_nominal_and_bc_with_legacy_real_prior(tmp_path, monkeypatch):
    bundle = tmp_path/"bundle.json"
    bundle.write_text(json.dumps({"task":"lift"}))
    planner = tmp_path/"configs/policies/lift.json"
    planner.parent.mkdir(parents=True)
    planner.write_text("{}")
    provenance = dict(task="lift", vision="bundle.json", vision_sha256=digest(bundle), planner_sha256=digest(planner),
                      camera_stride=2)
    prior = tmp_path/"real_encoder.pt"
    policy.save_actor(prior, policy.LocalActor(), stage="eai_metric_encoder_zero_residual", **provenance)
    feedback = imitation.feedback_contract("lift", ["verify_grasp", "adaptive_hover"])
    cache_meta = dict(provenance, training_seeds=[11], validation_seeds=[12], teacher=teacher.METHOD,
                      action_contract=policy.FORMAT, action_limits_rad=policy.LOCAL_LIMITS.tolist(), **feedback)
    cache = tmp_path/"collected.npz"
    imitation.data_arrays(cache, groups(), cache_meta)
    args = SimpleNamespace(root=tmp_path, output=tmp_path/"fit", task="lift", bundle=bundle, mode="fit",
        prior=prior, physical_features=cache, feedback=None, workers=1, camera_stride=2, train_layouts=1,
        validation_layouts=1, batch_size=1, epochs=1, aux_epochs=1, train_seed=11, validation_seed=12, seed=1,
        lr=.001, noise=.003, device="cpu")
    monkeypatch.setattr(imitation, "fit", lambda *a: {})
    final = imitation.run(args)
    for f in (final, args.output/"nominal.pt"):
        _, record = policy.load_actor(f, task="lift")
        assert record["feedback"] == feedback["feedback"]
    assert json.loads((args.output/"protocol.json").read_bytes())["feedback"] == feedback["feedback"]


def test_both_physical_worker_factories_pass_the_same_controls(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(policy, "build_policy", lambda *a, feedback=None: calls.append(feedback))
    opts = {"overlap_handoff": True}
    for factory in (imitation.init_worker, paired.init_worker):
        factory(tmp_path, "sort", "bundle.json", "cpu", 2, opts)
    assert calls == [opts, opts]


def test_pairing_new_controls_replays_both_branches_and_exports_matching_actors(monkeypatch, tmp_path):
    root = tmp_path
    source = root/"old"
    source.mkdir()
    bundle = root/"bundle.json"
    bundle.write_text(json.dumps({"task":"lift"}))
    planner = root/"configs/policies/lift.json"
    planner.parent.mkdir(parents=True)
    planner.write_text("{}")
    opts = dict(task="lift", vision="bundle.json", vision_sha256=digest(bundle), planner_sha256=digest(planner), camera_stride=2)
    nominal = source/"nominal.pt"
    prior = source/"real_encoder.pt"
    policy.save_actor(nominal, policy.LocalActor(), stage="metric_nominal", **opts)
    policy.save_actor(prior, policy.LocalActor(), stage="eai_metric_encoder_zero_residual", parent_sha256=digest(nominal), **opts)
    (source/"real_prior.json").write_text(json.dumps(dict(checkpoint_sha256=digest(prior), head_discarded=True,
        data=dict(task="lift", action_contract="eai_auxiliary_measured_delta_v1", vision_sha256=digest(bundle), camera_stride=2))))
    recipe = dict(opts, training_seeds=[11, 21], validation_seeds=[12, 22], teacher=teacher.METHOD,
                  teacher_sha256=digest(teacher.__file__), action_contract=policy.FORMAT,
                  action_limits_rad=policy.LOCAL_LIMITS.tolist(), noise_std_rad=.003)
    (source/"protocol.json").write_text(json.dumps(recipe))
    out = root/"paired"
    args = SimpleNamespace(root=root, source=source, output=out, task="lift", bundle=None, workers=1, device="cpu",
        collector_device="cpu", collect_only=False, rerun_expert=False, train_count=None, validation_count=None,
        extra_train=[], extra_validation=[], min_rescues=1, rescue_share=.5, epochs=1, batch_size=1, lr=.0003,
        seed=419, feedback=["verify_grasp"])
    opts_used = []
    monitor_pins=[]
    def record_worker(*args):
        opts_used.append(args[-2])
        monitor_pins.append(args[-1])
    monkeypatch.setattr(paired, "init_worker", record_worker)
    monkeypatch.setattr(paired, "head_fit", lambda *args: {})
    def fake_collect(job):
        split, seed, cached, dest, _, contract, *_ = job
        assert cached is None
        g = groups()[split]
        g["seed"][:] = seed
        reference = seed < 20
        base = dict(success=reference, verified_success=reference, observed_rows=2,
                    verified_arms=["right"] if reference else [], nonzero_ticks_by_axis=[0]*6)
        expert = dict(base, success=True, verified_success=True, verified_arms=["right"], nonzero_ticks_by_axis=[0]*5+[2])
        selected = paired.choose(base, expert)
        record = dict(split=split, seed=seed, strength=(0.,.55,1.)[seed%3], nominal=base, expert=expert, selected=selected)
        imitation.atomic_npz(dest, dict(g, record=json.dumps(record), contract=contract))
        return split, seed, selected
    monkeypatch.setattr(paired, "collect", fake_collect)
    final = paired.run(args)
    assert opts_used == [{"verify_grasp":True}]
    for path in (final, out/"nominal.pt"):
        _, m = policy.load_actor(path, task="lift")
        assert m["feedback"] == opts_used[0]
        assert m["retry_monitor_sha256"] == monitor_pins[0]
    receipt = json.loads((out/"fit.json").read_bytes())
    assert receipt["parent_sha256"] == digest(prior)
    assert receipt["nominal_sha256"] == digest(out/"nominal.pt") != digest(nominal)
    protocol = json.loads((out/"protocol.json").read_bytes())
    assert protocol["feedback"] == opts_used[0] and not protocol["cached_expert_allowed"]
    assert len(protocol["retry_monitor_sha256"]) == 64
    assert protocol["retry_monitor_sha256"] == monitor_pins[0]
    with np.load(out/"metric_features.npz", allow_pickle=False) as cache:
        assert json.loads(cache["metadata"].item())["feedback"] == opts_used[0]
