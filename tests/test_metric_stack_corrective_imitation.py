from math import atanh
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import vision
from embodied_project.strategies.metric_stack import corrective_data as data
from embodied_project.strategies.metric_stack import corrective_imitation as fit
from embodied_project.strategies.metric_stack import evaluate, policy, release_clearance, sac, teacher_handoff_probe
from embodied_project.workspace import write_json


def record_scene(folder, actor, signature, seed, bc_wins, teachers, *, native=False):
    cond = f"condition-{seed}"
    windows = np.random.default_rng(seed).normal(size=(5, 4, 48)).astype(np.float32)
    branches = {}
    for name, tick, wins in [("bc", None, bc_wins)] + [(f"teacher_{t}", t, w) for t, w in teachers.items()]:
        x = windows.copy()
        if tick is not None:
            x[tick + 1:] += tick + .5
        with torch.no_grad():
            bc = actor(torch.from_numpy(x)).numpy()
        records = []
        for i, window in enumerate(x):
            expert = np.array([.3, -.1, 0, 1. if i == len(x) - 1 else -1.], np.float32)
            take = tick is not None and i >= tick
            records.append(dict(windows=window, bc_actions=bc[i], expert_actions=expert,
                                executed_actions=expert if take else bc[i], tick=i, teacher_control=take, decision_phase="align",
                                truth_error_m=np.full(3, np.nan)))  # No truth enters the model.
        path = teacher_handoff_probe.write_windows(folder / "windows" / name, seed, name, records, signature, cond, wins,
                                                  observation_only=native)
        branches[name] = dict(success=wins, audit={"matched": True}, handoff={"tick": tick} if tick is not None else None,
                              decisions=len(x), takeover_decisions=len(x)-tick if tick is not None else 0,
                              condition_sha256=cond, window_file=path.relative_to(folder).as_posix(), window_sha256=digest(path))
        if native:
            branches[name]["audit"].update(condition_matched=True, common_noise_matched=True, common_noise_steps=0)
            branches[name]["entry_audit"] = branches[name]["audit"]
    (folder / "scenes").mkdir(parents=True, exist_ok=True)
    initial = dict(sha256=cond)
    if native:
        initial.update(teacher_handoff_probe.native_evidence(seed))
    write_json(folder / "scenes" / f"{seed}.json", dict(seed=seed, strength=1., initial=initial, branches=branches))


def test_latest_rescue_starts_on_student_and_shards_are_bound(tmp_path):
    torch.set_num_threads(1)
    actor = policy.LocalActor()
    record_scene(tmp_path, actor, "bc", 5, False, {0: True, 2: True})
    samples = data.Examples()
    row = data.add_scene(tmp_path, 5, [2, 0], "bc", samples)
    assert row["selected"] == "teacher_2" and row["corrective_ticks"] == 3 and not samples.soft
    with np.load(tmp_path / "windows/bc/scene-0000000005.npz") as baseline:
        np.testing.assert_array_equal(samples.hard[0][1][0], baseline["windows"][2])
    with pytest.raises(ValueError, match="receipt"):
        data.add_scene(tmp_path, 5, [2, 0], "another-actor", data.Examples())
    path = tmp_path / "windows/teacher_2/scene-0000000005.npz"
    with path.open("ab") as stream:
        stream.write(b"edited")
    with pytest.raises(ValueError, match="fingerprint"):
        data.add_scene(tmp_path, 5, [2, 0], "bc", data.Examples())


def test_verified_on_policy_history_and_control_command(tmp_path):
    actor = policy.LocalActor()
    record_scene(tmp_path, actor, "bc", 8, False, {2: True})
    scene_path = tmp_path / "scenes/8.json"
    scene = sac.read(scene_path)
    row = scene["branches"]["teacher_2"]
    shard = tmp_path / row["window_file"]
    with np.load(shard) as src:
        arrays = dict(src)
    arrays["windows"][2, 0, 0] += .1
    np.savez(shard, **arrays)
    row["window_sha256"] = digest(shard)
    write_json(scene_path, scene)
    with pytest.raises(ValueError, match="student's RGB/q"):
        data.add_scene(tmp_path, 8, [2], "bc", data.Examples())
    arrays["teacher_control"][2] = False
    np.savez(shard, **arrays)
    row["window_sha256"] = digest(shard)
    write_json(scene_path, scene)
    with pytest.raises(ValueError, match="executed decisions"):
        data.add_scene(tmp_path, 8, [2], "bc", data.Examples())


def test_soft_student_gate_uses_original_probability_and_hard_uses_physical_vote():
    actor = policy.LocalActor()
    with torch.no_grad():
        actor.mean.bias[3] = atanh(.25)
    x = np.zeros((3, 4, 48), np.float32)
    soft = fit.prepare([(5, x, None)], actor, "cpu", True)
    probability = torch.sigmoid(torch.tensor(2 * (atanh(.25) - atanh(.5))))
    torch.testing.assert_close(soft[1][:, 3], probability.expand(3))
    fit.action_error(actor, soft[0], soft[1]).mean().backward()
    assert max(p.grad.abs().max() for p in actor.parameters() if p.grad is not None) < 1e-7
    actions = np.zeros((3, 4), np.float32)
    actions[:, 3] = [-1., 1., 1.]
    hard = fit.prepare([(5, x, actions)], actor, "cpu", False)
    torch.testing.assert_close(hard[1][:, 3], torch.tensor([0., 1., 1.]))
    np.testing.assert_allclose(fit.hard_vote_weights(hard), [1.5, .75], atol=1e-6)


@pytest.mark.parametrize("clear_release", [False, True], ids=["original", "native-clear-release"])
def test_publishes_frozen_lineage_zero_and_held_out_layouts(tmp_path, monkeypatch, clear_release):
    torch.set_num_threads(1)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    for name in ("prefix", "vision"):
        (frozen / name).write_text(name)
    sources = {}
    for name in ("prefix", "vision"):
        sources[name] = f"frozen/{name}"
        sources[name + "_sha256"] = digest(frozen / name)
    sources.update(alignment=None, alignment_sha256=None)
    parent = tmp_path / "parent"
    zero = policy.save_actor(parent / "zero.pt", policy.LocalActor(), stage="metric_stack_zero", **sources)
    actor = policy.LocalActor()
    with torch.no_grad():
        actor.mean.bias[3] = atanh(.25)
    bc = policy.save_actor(parent / "bc.pt", actor, stage="metric_stack_physical_bc", **sources)
    write_json(parent / "protocol.json", dict(sources, training_seeds=[71], validation_seeds=[92]))
    write_json(parent / "fit.json", dict(actor_sha256=digest(bc), zero_sha256=digest(zero)))
    if clear_release:
        released = tmp_path / "clear-release"
        release_clearance.package(tmp_path, bc, released)
        bc, zero = released / "bc.pt", released / "zero.pt"
    monkeypatch.setattr(vision, "MetricSensor", lambda *a, **kw: SimpleNamespace(split_seeds={"training":[123], "validation":[124]}))
    monkeypatch.setattr(fit, "replay_parent", lambda *a: pytest.fail("Old supervision was opened without replay"))
    folder = tmp_path / "probe"
    seeds = [2, 5, 8, 11]
    for seed in seeds:
        record_scene(folder, actor, digest(bc), seed, seed == 8, {0: True, 2: seed in (2, 5)}, native=clear_release)
    probe = dict(format="stack_training_teacher_handoff_v1", purpose="training", record_windows=True,
                 bc_sha256=digest(bc), feedback={}, first=2, stride=3, seeds=seeds, handoffs=[0, 2],
                 source_sha256={k:sources[k+"_sha256"] for k in ("prefix", "vision", "alignment")})
    if clear_release:
        probe.update(teacher_handoff_probe.native_protocol(), feedback={"clear_release_v1": True},
                     policy_sha256=digest(policy.__file__), teacher_sha256=digest(teacher_handoff_probe.teacher.__file__),
                     release_controller_sha256=digest(release_clearance.__file__))
    write_json(folder / "protocol.json", probe)
    args = SimpleNamespace(root=tmp_path, bc=bc, probe=[folder], output=Path("fit"), updates=4,
                           batch_size=16, lr=.001, seed=17, device="cpu", replay_parent_features=False, exclude_protocol=[])
    candidate = fit.run(args)
    new, meta = policy.load_actor(candidate)
    receipt, protocol = sac.read(candidate.parent / "fit.json"), sac.read(candidate.parent / "protocol.json")
    assert digest(candidate) == receipt["actor_sha256"] and receipt["optimizer_updates"] == 4
    assert digest(candidate.parent / "zero.pt") == digest(zero)
    assert set(protocol["training_seeds"]) == {5, 8, 11, 71}
    assert set(protocol["validation_seeds"]) == {2, 92}
    assert receipt["before"]["validation"]["hard"]["decisions"] == 3
    assert receipt["before"]["training"]["hard"]["decisions"] == 8
    assert receipt["before"]["training"]["soft"]["vote_disagreement"] == 0
    assert meta["stage"] == "metric_stack_physical_bc" and meta["parent_sha256"] == digest(bc)
    assert meta["supervision_protocol_sha256"] == digest(candidate.parent / "protocol.json") == receipt["protocol_sha256"]
    assert receipt["weights_sha256"] != receipt["parent_weights_sha256"]
    corpus = sac.read(candidate.parent / "corpus.json")
    assert corpus["parent_training_replay"] is None and corpus["collection_conditions"]["observation_only"] is clear_release
    if clear_release:
        assert meta["feedback"] == {"clear_release_v1": True}
        assert protocol["release_controller_sha256"] == digest(release_clearance.__file__)
        assert protocol["release_contract"] == release_clearance.CONTRACT
        original_conditions = tmp_path / "old-probe"
        original_conditions.mkdir()
        full = {k:v for k,v in probe.items() if k not in teacher_handoff_probe.native_protocol()}
        write_json(original_conditions / "protocol.json", full)
        with pytest.raises(ValueError, match="different collection conditions"):
            fit.run(SimpleNamespace(**{**vars(args), "probe":[folder, original_conditions], "output":Path("mixed")}))
        write_json(original_conditions / "protocol.json", dict(probe, release_controller_sha256="older"))
        with pytest.raises(ValueError, match="different release controller"):
            fit.run(SimpleNamespace(**{**vars(args), "probe":[original_conditions], "output":Path("stale")}))
    for name, tensor in actor.log_std.state_dict().items():
        torch.testing.assert_close(new.log_std.state_dict()[name], tensor, rtol=0, atol=0)
    assert evaluate.artifact("bc", candidate, meta, meta["stage"])["weights_sha256"] == receipt["weights_sha256"]
    excluded, _, _ = sac.excluded_layouts(tmp_path, candidate, meta)
    assert {2, 5, 8, 11, 71, 92, 123, 124} <= excluded
    protocol["training_seeds"] = []
    write_json(candidate.parent / "protocol.json", protocol)
    with pytest.raises(ValueError, match="pinned supervision"):
        sac.excluded_layouts(tmp_path, candidate, meta)
    args.output = Path("leaking")
    forbidden = tmp_path / "evaluation.json"
    write_json(forbidden, {"seeds":[5]})
    args.exclude_protocol = [forbidden]
    with pytest.raises(ValueError, match="overlaps"):
        fit.run(args)


def test_native_fit_rejects_scripted_release_windows_and_mislabeled_image_case(tmp_path):
    actor = policy.LocalActor()
    record_scene(tmp_path, actor, "bc", 5, False, {2: True}, native=True)
    scene_path = tmp_path / "scenes/5.json"
    scene = sac.read(scene_path)
    with pytest.raises(ValueError, match="Scene camera profile"):
        data.add_scene(tmp_path, 5, [2], "bc", data.Examples())
    row = scene["branches"]["teacher_2"]
    shard = tmp_path / row["window_file"]
    with np.load(shard) as original:
        arrays = dict(original)
    arrays["decision_phase"][-1] = "release"
    np.savez(shard, **arrays)
    row["window_sha256"] = digest(shard)
    write_json(scene_path, scene)
    with pytest.raises(ValueError, match="learned decision phase"):
        data.add_scene(tmp_path, 5, [2], "bc", data.Examples(), observation_only=True)
    scene["initial"]["camera_case_sha256"] = teacher_handoff_probe.native_evidence(8)["camera_case_sha256"]
    write_json(scene_path, scene)
    with pytest.raises(ValueError, match="registered training seed"):
        data.add_scene(tmp_path, 5, [2], "bc", data.Examples(), observation_only=True)
