"""Front-head compatibility, masked supervision and calibration without rollouts or training."""
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from embodied_project.strategies.grasp_vision.model import GraspVision
from embodied_project.strategies.grasp_vision.train import Shard
from embodied_project.strategies.metric_contact.front_visibility import (
    FrontHeads, FrontSensor, evidence, front_features, save_artifact,
)
from embodied_project.strategies.metric_contact.front_visibility_fit import (calibrate, compare_positions, inventory,
                                                                            masked_loss, publication_evidence,
                                                                            publish_positions, read_scene)
from embodied_project.strategies.metric_contact.vision import TaskVision, _images


def base_sensor(task):
    legacy = task == "lift"
    model = (GraspVision() if legacy else TaskVision(task)).requires_grad_(False).eval()
    return SimpleNamespace(model=model, task=task, colors=("red",) if legacy else ("red", "green"), legacy_lift=legacy,
                           device=torch.device("cpu"), bundle_sha256="base", checkpoint_sha256="checkpoint",
                           outline_sha256="detector", split_seeds={"training": [], "validation": []},
                           encode_views=lambda x: model.encode_rgb(_images(x)))


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
def test_new_xy_starts_at_published_xy_and_single_frame_abstains(tmp_path, task):
    base = base_sensor(task)
    heads = FrontHeads(base)
    rgb = np.random.default_rng(1).integers(0, 256, (1, 96, 128, 3), dtype=np.uint8)
    native = base.encode_views(rgb)
    features = front_features(base, native, base.colors)
    previous = {"red": base.model.front_from_features(native)} if base.legacy_lift else base.model.front(native, base.colors)
    with torch.no_grad():
        for i, c in enumerate(base.colors):
            xy, _ = heads.heads[c](features[:, i])
            torch.testing.assert_close(xy, previous[c], rtol=0., atol=0.)
            heads.heads[c].visibility[-1].weight.zero_()
            heads.heads[c].visibility[-1].bias.fill_(-5. if i == 0 else 5.)
    path = tmp_path/"front.pt"
    save_artifact(path, heads, base, thresholds={c: .7 for c in base.colors},
                  split_seeds={"training": [5], "validation": [6]}, direct_split_seeds={"training": [5], "validation": [6]},
                  epoch=1, selection="test")
    front = FrontSensor(base, path)
    one, batch = front.predict(rgb[0]), front.predict_batch(rgb, colors=tuple(reversed(base.colors)))
    assert one["red"].xy is None and batch["red"][2].tolist() == [False]
    for c in base.colors:
        np.testing.assert_allclose(batch[c][0][0], previous[c][0].numpy(), atol=1e-7)
    if not base.legacy_lift:
        np.testing.assert_array_equal(one["green"].xy, batch["green"][0][0])
    assert front.split_seeds["validation"] == [6]
    assert not any(p.requires_grad for p in base.model.parameters())
    base.bundle_sha256 = "another"
    with pytest.raises(ValueError, match="base_bundle_sha256"):
        FrontSensor(base, path)


def test_partial_and_hidden_have_no_xy_gradient_and_receive_visibility_supervision():
    hidden, partial, clear = evidence([0, 1, 0, 1], [0., 7.9, 8., 8.])
    assert hidden.tolist() == [1, 0, 0, 0]
    assert partial.tolist() == [0, 1, 1, 0]
    assert clear.tolist() == [0, 0, 0, 1]
    xy, logits = torch.zeros(4, 2, requires_grad=True), torch.zeros(4, requires_grad=True)
    target = torch.full((4, 2), float("nan"))
    target[-1] = .05
    loss = masked_loss(xy, logits, target, torch.from_numpy(clear))
    loss.backward()
    assert torch.isfinite(loss) and not xy.grad[:3].any() and xy.grad[-1].abs().sum() > 0
    assert (logits.grad[:3] > 0).all() and logits.grad[-1] < 0
    xy.grad = None
    masked_loss(xy, logits, target, torch.zeros(4, dtype=torch.bool)).backward()
    assert xy.grad is None


def test_calibration_handles_ties_partial_layout_balance_and_missing_evidence():
    p = np.array([.9, .4, .91, .91, .6, .92, 1., .99], np.float32)
    typ = np.array([0, 0, 1, 1, 1, 2, 2, 2])
    seed = np.array([0, 1, 2, 2, 3, 0, 1, 3])
    t = calibrate(p, seed, typ==0, typ==1, typ==2)
    assert .91 < t < .92 and not (p[typ<2] >= t).any() and (p[typ==2] >= t).all()
    assert calibrate(p, seed, np.zeros_like(typ, bool), typ==1, typ==2) > 1.


@pytest.mark.parametrize("legacy", [False, True])
def test_both_archive_formats_produce_identical_per_color_evidence(tmp_path, legacy):
    path = tmp_path/"a.npz"
    xy, visible, area = np.full((3, 1, 2), .03), np.array([[0], [1], [1]]), np.array([[0.], [2.], [21.]])
    data = dict(seed=np.array([4, 4, 4]), phase=np.array([-1, 3, 4]), strength=np.ones(3),
                front=np.zeros((3, 3, 96, 128), np.uint8))
    if legacy:
        data.update(format="lift_grasp_rgb_supervision_v1", front_xy=xy[:, 0],
                    front_visible=visible[:, 0], front_red_area_px=area[:, 0])
    else:
        data.update(format="metric_contact_rgb_supervision_v1", task="lift", colors=["red"],
                    front_xy=xy, front_visible=visible, front_area_px=area)
    np.savez(path, **data)
    sample = read_scene(Shard(path, 3, {4}), "lift", ("red",))
    np.testing.assert_array_equal(sample["clear"][:, 0], [0, 0, 1])
    np.testing.assert_array_equal(sample["front_xy"], xy)


def test_inherited_training_seeds_cannot_appear_in_validation_or_blind(tmp_path):
    for kind, seed in (("training", 1), ("validation", 2), ("blind", 3)):
        (tmp_path/kind).mkdir()
        path = tmp_path/kind/f"scene-{seed:010d}.npz"
        if kind == "blind":
            path.write_bytes(b"blind contents must never be opened")
        else:
            np.savez(path, seed=np.array([seed]))
    shards, direct, lineage = inventory([tmp_path], {"training": [4], "validation": [5]})
    assert len(shards["blind"]) == 1 and direct["training"] == [1] and lineage["training"] == [1, 4]
    with pytest.raises(ValueError, match="leakage"):
        inventory([tmp_path], {"training": [3], "validation": []})


def test_position_rule_protects_clear_query_and_reports_fallback_cohorts():
    # Ground-truth visibility and the frozen gate are identical for both candidates.
    seed = np.arange(40)
    clear, accepted, query = seed >= 0, seed != 1, seed < 12
    old = np.where(query, 2., 16.)
    fine = np.where(query, 2.1, 4.)
    report = compare_positions(old, fine, seed, clear, query, accepted, "validation")
    assert report["chosen"] == "old" and report["query_fallback"] is None
    assert report["old"]["accepted_clear_planner_query"]["frames"] == 11
    assert report["protected_cohorts"] == ["clear_planner_query", "accepted_clear_planner_query"]
    assert compare_positions(old, fine, seed, clear, query, accepted, "fine")["chosen"] == "fine"
    # Two planning layouts cannot establish a planning P90; all 40 clear scenes remain paired.
    sparse = compare_positions(old, fine, seed, clear, seed < 2, accepted, "validation")
    assert sparse["chosen"] == "fine" and sparse["query_fallback"] and sparse["protected_cohorts"] == ["clear"]
    assert sparse["chosen_metrics"]["clear"]["scenes"] == 40


def test_guard_includes_the_deployed_subset_and_ties_keep_original():
    n = 50
    seed, clear, accepted = np.arange(n), np.ones(n, bool), np.arange(n) < 12
    old = np.where(accepted, 2., 20.)
    fine = np.where(accepted, 2.5, 4.)
    report = compare_positions(old, fine, seed, clear, clear, accepted, "validation")
    assert report["chosen"] == "old" and "accepted_clear_planner_query" in report["reason"]
    assert compare_positions(old, old, seed, clear, clear, accepted, "validation")["chosen"] == "old"


def test_composed_artifact_restores_old_xy_by_color_and_keeps_new_visibility(tmp_path):
    base = base_sensor("sort")
    heads = FrontHeads(base)
    old = FrontHeads(base)
    features = torch.rand(12, 2, 120)
    thresholds = dict(red=.7, green=.8)
    with torch.no_grad():
        for i, c in enumerate(base.colors):
            heads.heads[c].position[-1].bias.add_(2.)
            heads.heads[c].visibility[-1].weight.zero_()
            heads.heads[c].visibility[-1].bias.fill_(3.+i)
        saved_vis = {c: {k: v.clone() for k, v in heads.heads[c].visibility.state_dict().items()} for c in base.colors}
        green_fine_weights = {k: v.clone() for k, v in heads.heads["green"].position.state_dict().items()}
        truth = torch.stack([old.heads["red"](features[:, 0])[0], heads.heads["green"](features[:, 1])[0]], 1)
    val = dict(features=features, clear=np.ones((12, 2), bool), query=np.ones(12, bool),
               phase=np.zeros(12), seed=np.arange(12), front_xy=truth.numpy())
    selection = publish_positions(heads, base, val, thresholds, 5, "validation")
    assert selection["colors"]["red"]["chosen"] == "old" and selection["colors"]["green"]["chosen"] == "fine"
    assert selection["colors"]["red"]["chosen_metrics"]["accepted_clear_planner_query"]["scenes"] == 12
    path = tmp_path/"best.pt"
    save_artifact(path, heads, base, thresholds=thresholds, split_seeds={"training": [], "validation": []},
                  direct_split_seeds={"training": [], "validation": []}, epoch=4, selection="test",
                  position_selection=selection)
    deployed = FrontSensor(base, path)
    assert deployed.position_selection == selection and deployed.thresholds == thresholds
    for c in base.colors:
        for k, v in deployed.model.heads[c].visibility.state_dict().items():
            torch.testing.assert_close(v, saved_vis[c][k], rtol=0, atol=0)
    for k, v in deployed.model.heads["red"].position.state_dict().items():
        torch.testing.assert_close(v, base.model.front_heads["red"].network.readout.state_dict()[k], rtol=0, atol=0)
    for k, v in deployed.model.heads["green"].position.state_dict().items():
        torch.testing.assert_close(v, green_fine_weights[k], rtol=0, atol=0)


def test_each_color_needs_independent_hidden_clear_and_nonzero_clear_coverage():
    colors = ("red", "green")
    counts = {s: {c: dict(hidden=3, partial=0, clear=8) for c in colors} for s in ("training", "validation")}
    metrics = {c: {"hidden": dict(frames=3, accepted=0), "clear": dict(frames=8, accepted=3),
                   "partial": dict(frames=0, accepted=0, scene_accept_rate=None)} for c in colors}
    assert publication_evidence(counts, metrics)["eligible"]
    counts["training"]["red"]["hidden"] = 0
    counts["training"]["green"]["clear"] = 0
    counts["validation"]["red"]["hidden"] = 0
    counts["validation"]["green"]["clear"] = 0
    metrics["red"]["clear"]["accepted"] = 0
    metrics["green"]["clear"] = dict(frames=0, accepted=0)
    decision = publication_evidence(counts, metrics)
    assert not decision["eligible"]
    assert {(v["color"], v["split"], v["code"]) for v in decision["issues"]} == {
        ("red", "training", "missing_hidden"), ("green", "training", "missing_clear"),
        ("red", "validation", "missing_hidden"), ("green", "validation", "missing_clear"),
        ("red", "validation", "all_clear_rejected")}
    assert all(v["action"] for v in decision["issues"])


@pytest.mark.parametrize("qualified", [False, True])
def test_fit_publication_and_default_loader_agree_without_model_updates(tmp_path, monkeypatch, qualified):
    """Exercise the real output path with fixed validation readings and a no-op optimizer."""
    from embodied_project.strategies.metric_contact import front_visibility_fit as fit
    from embodied_project.strategies.metric_contact.front_visibility import FEATURES
    base = base_sensor("lift")
    features = torch.zeros(6, 1, FEATURES)
    hidden = np.array([qualified, False, False, False, False, False])[:, None]
    d = dict(features=features, seed=np.arange(6), query=np.ones(6, bool), phase=np.full(6, -1),
             front_xy=np.zeros((6, 1, 2), np.float32), hidden=hidden, partial=np.zeros_like(hidden),
             clear=~hidden, strength=np.ones(6))
    evidence_counts = {s: [1+i] for i, s in enumerate(("training", "validation"))}
    monkeypatch.setattr(fit, "MetricSensor", lambda *_args, **_kwargs: base)
    def fixed_heads(sensor):
        heads = FrontHeads(sensor)
        with torch.no_grad():
            heads.heads["red"].visibility[-1].weight.zero_()
            heads.heads["red"].visibility[-1].bias.fill_(2.)
        return heads
    monkeypatch.setattr(fit, "FrontHeads", fixed_heads)
    monkeypatch.setattr(fit, "inventory", lambda *_: (evidence_counts, evidence_counts, evidence_counts))
    monkeypatch.setattr(fit, "cache", lambda *_: d)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *_args, **_kwargs: None)
    metrics = {"red": dict(hidden=dict(frames=int(hidden.sum()), accepted=0),
                           partial=dict(frames=0, accepted=0, scene_accept_rate=None),
                           clear=dict(frames=int((~hidden).sum()), accepted=3 if qualified else 0))}
    threshold = {"red": .75 if qualified else 1.0000001192092896}
    monkeypatch.setattr(fit, "validate", lambda *_: (metrics, threshold, 4.))
    args = SimpleNamespace(epochs=1, batch_size=4, encode_batch_size=4, steps_per_epoch=1, xy_lr=.001,
                           visibility_lr=.001, root=tmp_path, output=tmp_path/"fit", seed=1, device="cpu",
                           base_bundle="base", data=[tmp_path/"data"], position_selection="validation")
    result = fit.run(args)
    assert json.loads((args.output/"summary.json").read_text("utf8")) == result
    assert (args.output/"last.pt").is_file() and (args.output/"best.pt").is_file() == qualified
    assert (args.output/"best_validation.json").is_file() == qualified
    assert result["publication"]["eligible"] == qualified and (result["best"] is not None) == qualified
    assert result["status"] == ("released" if qualified else "diagnostic_only")
    with pytest.raises(ValueError, match="Diagnostic-only"):
        FrontSensor(base, args.output/"last.pt")
    assert FrontSensor(base, args.output/"last.pt", allow_diagnostic=True).thresholds == threshold
    if qualified:
        assert FrontSensor(base, args.output/"best.pt").publication["eligible"]
    else:
        assert result["eligible_epochs"] == 0 and result["release_artifact"] is None
        assert {v["code"] for v in result["publication"]["issues"]} == {"missing_hidden", "all_clear_rejected"}


def test_earlier_unmarked_all_reject_lift_checkpoint_is_diagnostic(tmp_path):
    base = base_sensor("lift")
    path = tmp_path/"best.pt"
    save_artifact(path, FrontHeads(base), base, thresholds={"red": 1.0000001192092896},
                  split_seeds={"training": [1], "validation": [2]}, direct_split_seeds={}, epoch=2, selection="legacy")
    with pytest.raises(ValueError, match="no usable clear acceptance"):
        FrontSensor(base, path)
    assert FrontSensor(base, path, allow_diagnostic=True).thresholds["red"] > 1.
