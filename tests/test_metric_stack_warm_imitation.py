import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import vision
from embodied_project.strategies.metric_stack import evaluate, imitation, policy, sac
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import write_json


@pytest.fixture
def materials(tmp_path, monkeypatch):
    deps = tmp_path / "dependencies"
    deps.mkdir()
    sources = dict(task="stack", alignment=None, alignment_sha256=None)
    for key in ("prefix", "vision"):
        file = deps / key
        file.write_bytes(key.encode())
        sources.update({key:str(file.relative_to(tmp_path)), key+"_sha256":digest(file)})
    write_json(deps / "protocol.json", dict(training_seeds=[90], validation_seeds=[91]))
    monkeypatch.setattr(vision, "MetricSensor",
                        lambda *args,**kwargs: SimpleNamespace(split_seeds={"training":[92], "validation":[93]}))
    previous = tmp_path / "previous"
    actor = policy.LocalActor()
    with torch.no_grad():
        actor.mean.bias.copy_(torch.tensor([.7,-.6,.2,.95]))
    feedback = {"verify_release":True}
    parent = policy.save_actor(previous/"bc.pt", actor, stage="metric_stack_physical_bc", feedback=feedback, **sources)
    common = dict(**sources, format=policy.FORMAT, action_contract=policy.FORMAT, schema=policy.SCHEMA,
                  feedback=feedback, original_prefix_feedback={})
    parent_protocol = dict(common, training_seeds=[70], validation_seeds=[71],
                           previously_exposed_layouts=[72], training_seed_domains=[[900,10]])
    write_json(previous/"protocol.json", parent_protocol)
    write_json(previous/"fit.json", dict(actor_sha256=digest(parent), actor_weights_sha256=actor_hash(actor),
                                        protocol_sha256=digest(previous/"protocol.json")))
    meta = dict(common, training_seeds=[201,202], validation_seeds=[301,302])
    features = tmp_path / "features.npz"
    rng = np.random.default_rng(4)
    x = rng.normal(size=(4, policy.HISTORY, policy.FRAME_SIZE)).astype(np.float32)
    labels = np.array([[0,0,0,-1], [0,.4,0,1], [-.3,0,0,-1], [0,0,.1,1]], np.float32)
    ticks, err = np.arange(4), np.zeros((4,3),np.float32)
    np.savez(features, metadata=json.dumps(meta), windows=x, actions=labels, train_seed=[201,201,202,202],
             train_tick=ticks, train_error_m=err, val_windows=x, val_actions=labels, validation_seed=[301,301,302,302],
             validation_tick=ticks, validation_error_m=err)
    return SimpleNamespace(root=tmp_path, bc=parent, actor=actor, features=features, meta=meta)


def test_real_fitter_starts_at_parent_keeps_zero_and_publishes_matching_source_history(materials):
    m = materials
    opts = SimpleNamespace(root=m.root, features=m.features, initial_actor=m.bc, output=Path("warm"),
                           epochs=1, batch_size=4, lr=1e-50, seed=17, device="cpu")
    path = imitation.run(opts)
    trained, meta = policy.load_actor(path)
    manifest, fit = sac.read(path.with_name("protocol.json")), sac.read(path.with_name("fit.json"))
    cache, groups = imitation.read(m.features)
    x,y,ids,t,_ = groups["validation"]
    epochs = (path.parent/"epochs.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(epochs[0])["validation"] == imitation.metrics(imitation.predict(m.actor,x,"cpu"),y,ids,t)
    assert fit["best_epoch"] == 0 and actor_hash(trained) == actor_hash(m.actor) == fit["actor_weights_sha256"]
    assert meta["parent_sha256"] == manifest["parent_bc_sha256"] == fit["parent_sha256"] == digest(m.bc)
    assert meta["supervision_protocol_sha256"] == fit["protocol_sha256"] == digest(path.with_name("protocol.json"))
    assert fit["actor_sha256"] == digest(path) and fit["parent_protocol_sha256"] == digest(m.bc.with_name("protocol.json"))
    assert set(manifest["previously_exposed_layouts"]) == {70,71,72,90,91,92,93}
    assert manifest["training_seed_domains"] == [[900,10]]
    assert all(manifest[k] == cache[k] for k in ("training_seeds","validation_seeds","feedback"))
    assert sac.demonstrations(m.features,meta,"cpu",manifest,match_imitation=True)[0].shape == (4,4,48)
    excluded, domains, _ = sac.excluded_layouts(m.root,path,meta)
    assert {70,71,72,90,91,92,93,201,202,301,302} <= excluded and domains == {(900,10)}
    zero = path.with_name("zero.pt")
    assert evaluate.artifact("zero",zero,meta,"metric_stack_zero")["sha256"] == fit["zero_sha256"]
    assert torch.count_nonzero(policy.load_actor(zero)[0](torch.from_numpy(x))) == 0
    opts.initial_actor = None
    with pytest.raises(ValueError,match="cannot replace"):
        imitation.run(opts)
    opts.output = Path("cold")
    cold = imitation.run(opts)
    cold_actor, cold_meta = policy.load_actor(cold)
    assert cold_meta["parent_sha256"] == digest(cold.with_name("zero.pt"))
    assert actor_hash(policy.load_actor(zero)[0]) == actor_hash(cold_actor) != actor_hash(trained)


@pytest.mark.parametrize(("change","error"),[
    ({"prefix_sha256":"different"}, "prefix_sha256"),
    ({"vision_sha256":"different"}, "vision_sha256"),
    ({"alignment_sha256":"different"}, "alignment_sha256"),
    ({"feedback":{}}, "feedback"),
    ({"original_prefix_feedback":{"adaptive_hover":True}}, "grasp rules"),
    ({"task":"sort"}, "supervised Stack"),
    ({"validation_seeds":[70]}, "already exposed"),
    ({"validation_seeds":[905]}, "already exposed"),
])
def test_rejects_incompatible_sources_or_leaked_validation(materials, change, error):
    m = materials
    with pytest.raises(ValueError,match=error):
        imitation.initial_actor(m.root, m.bc, dict(m.meta, **change))


def test_rejects_changed_parent_receipts_and_non_bc_stage(materials):
    m = materials
    fit = sac.read(m.bc.with_name("fit.json"))
    original = m.bc.with_name("protocol.json").read_bytes()
    with m.bc.with_name("protocol.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="fit receipt"):
        imitation.initial_actor(m.root,m.bc,m.meta)
    m.bc.with_name("protocol.json").write_bytes(original)
    payload = torch.load(m.bc,weights_only=True)
    payload["stage"] = "outcome_rloo"
    torch.save(payload,m.bc)
    write_json(m.bc.with_name("fit.json"), dict(fit, actor_sha256=digest(m.bc)))
    with pytest.raises(ValueError, match="supervised Stack"):
        imitation.initial_actor(m.root,m.bc,m.meta)


def test_source_and_cache_require_the_same_recorded_grasp_monitor(materials):
    from embodied_project.strategies.metric_retry.visual_lift import fingerprint

    m = materials
    payload = torch.load(m.bc,weights_only=True)
    controls = dict(feedback={"verify_grasp":True}, retry_monitor_sha256=fingerprint())
    payload.update(controls)
    torch.save(payload,m.bc)
    source, fit = m.bc.with_name("protocol.json"), m.bc.with_name("fit.json")
    parent = dict(sac.read(source), **controls, original_prefix_feedback={"verify_grasp":True})
    write_json(source, parent)
    fitted = dict(sac.read(fit), **controls, actor_sha256=digest(m.bc), protocol_sha256=digest(source))
    write_json(fit, fitted)
    current = dict(m.meta, **controls, original_prefix_feedback={"verify_grasp":True})
    initial, _ = imitation.initial_actor(m.root,m.bc,current)
    assert actor_hash(initial) == fitted["actor_weights_sha256"]
    with pytest.raises(ValueError,match="grasp rules"):
        imitation.initial_actor(m.root,m.bc,dict(current,retry_monitor_sha256=fingerprint(legacy=True)))
    write_json(fit, dict(fitted,retry_monitor_sha256=fingerprint(legacy=True)))
    with pytest.raises(ValueError,match="grasp rules"):
        imitation.initial_actor(m.root,m.bc,current)
