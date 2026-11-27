import json

import numpy as np
import pytest
import torch

from embodied_project.perception.front_supervision import audited_paths, read_data
from embodied_project.perception.front_localizer import TASK_MANIFEST_FORMAT, load_task_front
from embodied_project.perception.supervised_front import FORMAT, THRESHOLD, FrontOutput, SupervisedFront, load_front
from embodied_project.perception.train_front import initialize_model, objective
from embodied_project.policy.artifacts import digest


def test_hidden_and_unlabelled_coordinates_have_zero_training_gradient():
    valid = torch.tensor([[True, False], [True, True]])
    clear = torch.tensor([[True, False], [False, True]])
    mask = torch.zeros((2, 2, 4, 6))
    pred = FrontOutput(torch.zeros_like(mask, requires_grad=True), torch.zeros(2, 2, requires_grad=True),
                       torch.ones(2, 2, 2, requires_grad=True))
    xy = torch.zeros_like(pred.xy)
    def train_loss(target):
        return objective(pred, mask, target, valid, clear, torch.tensor(1.), torch.ones(2))
    correct = train_loss(xy)
    changed = xy.clone()
    changed[~clear] = 500
    torch.testing.assert_close(correct, train_loss(changed))
    correct.backward()
    assert torch.count_nonzero(pred.xy.grad[~clear]) == 0
    assert torch.count_nonzero(pred.xy.grad[clear]) == 4
    assert pred.visibility.grad[1, 0] > 0  # Observed and hidden is a visibility negative.
    assert pred.visibility.grad[0, 1] == 0  # Lift does not annotate green.


def test_equal_millimetre_errors_have_identical_xy_cost_and_gradient():
    mask = torch.zeros(1, 2, 4, 6)
    valid = torch.ones(1, 2, dtype=torch.bool)
    truth = torch.zeros(1, 2, 2)
    def result(dx, dy):
        position = torch.tensor([[[dx, dy], [dx, dy]]], requires_grad=True)
        pred = FrontOutput(mask, torch.zeros(1, 2), position)
        value = objective(pred, mask, truth, valid, valid, torch.tensor(1.), torch.ones(2))
        return value.detach(), torch.autograd.grad(value, position)[0]
    for error_m in (0.002, 0.010):
        x_loss, x_grad = result(error_m, 0.)
        y_loss, y_grad = result(0., error_m)
        torch.testing.assert_close(x_loss, y_loss)
        torch.testing.assert_close(x_grad, y_grad.flip(-1))
        assert x_grad[0, 0, 0] > 0


def test_read_data_preserves_tiny_partial_mask_and_missing_color(tmp_path):
    full_mask = np.zeros((2, 1, 96, 128), np.uint8)
    full_mask[0, 0, 10, 12] = 1
    path = tmp_path/"example.npz"
    np.savez(path, split="training", task="lift", colors=["red"], seed=np.array([18, 18]), roll_in="nominal",
             front=np.zeros((2, 3, 96, 128), np.uint8), front_mask_bits=np.packbits(full_mask, axis=-1),
             front_visible=np.array([[1], [0]]), front_area_px=np.array([[1.], [0.]]),
             front_xy=np.zeros((2, 1, 2), np.float32), strength=np.zeros(2))
    data = read_data([path], "training")
    assert data.masks[0, 0, 5, 6] == 1
    assert not data.clear.any()
    assert data.hidden.tolist() == [[False, False], [True, False]]
    assert data.valid.tolist() == [[True, False], [True, False]]


def test_portable_checkpoint_and_single_frame_decision(tmp_path):
    model = SupervisedFront().eval()
    for weight in model.parameters():
        weight.data.zero_()
    path = tmp_path/"front.pt"
    torch.save(dict(format=FORMAT, colors=["red", "green"], threshold=THRESHOLD, network=model.state_dict()), path)
    restored = load_front(path)
    rgb = np.zeros((480, 640, 3), np.uint8)
    for color, result in restored.predict(rgb).items():
        assert color in ("red", "green") and result["probability"] == .5
        np.testing.assert_equal(result["xy"], [0, 0])
    with torch.no_grad():
        restored.readout[-1].bias[2] = -.1
    assert all(row["xy"] is None for row in restored.predict(rgb).values())


def test_moved_audited_scene_must_match_original_hash(tmp_path):
    scene = tmp_path/"sort"/"data"/"training"/"scene-0000000018.npz"
    scene.parent.mkdir(parents=True)
    scene.write_bytes(b"original")
    receipt = tmp_path/"sort"/"fit-label-check"/"data_audit.json"
    receipt.parent.mkdir()
    receipt.write_text(json.dumps(dict(complete=True, issues=[], shards=[dict(split="training",
        path=r"Z:\machine\sort\data\training\scene-0000000018.npz", sha256=digest(scene))])), encoding="utf8")
    assert audited_paths([receipt], "training") == [scene]
    scene.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed audited scene"):
        audited_paths([receipt], "training")


def test_task_model_returns_only_annotated_colors_and_checks_routing(tmp_path):
    path = tmp_path/"weights.pt"
    net = SupervisedFront().eval()
    torch.save(dict(format=FORMAT, colors=["red", "green"], threshold=THRESHOLD, network=net.state_dict(),
                    fit_tasks=["lift"], supported_colors=["red"]), path)
    entry = dict(weights=path.name, sha256=digest(path))
    manifest = tmp_path/"tasks.json"
    manifest.write_text(json.dumps(dict(format=TASK_MANIFEST_FORMAT, tasks=dict(lift=entry, stack=entry))))
    lift = load_task_front(manifest, "lift")
    rgb = np.zeros((96, 128, 3), dtype=np.uint8)
    assert list(lift.predict(rgb)) == ["red"]
    with pytest.raises(ValueError, match="Unsupported"):
        lift.predict(rgb, ["green"])
    with pytest.raises(ValueError, match="does not match"):
        load_task_front(manifest, "stack")
    with pytest.raises(ValueError, match="No supervised"):
        load_task_front(manifest, "sort")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="has changed"):
        load_task_front(manifest, "lift")


def test_task_transfer_preserves_metre_decoder_and_split_roles(tmp_path):
    source = SupervisedFront().eval()
    source.xy_center.copy_(torch.tensor([.12, -.21]))
    source.xy_scale.copy_(torch.tensor([.041, .095]))
    checkpoint = tmp_path/"weights.pt"
    torch.save(dict(format=FORMAT, colors=["red", "green"], threshold=THRESHOLD, network=source.state_dict()), checkpoint)
    (tmp_path/"split_seeds.json").write_text(json.dumps(dict(training=[1, 2], validation=[3, 4])))
    splits = dict(training=[1], validation=[4])
    transferred = initialize_model(checkpoint, splits, "cpu", transfer=True)
    frame = torch.arange(3*96*128).to(torch.uint8).reshape(1, 3, 96, 128)
    with torch.inference_mode():
        torch.testing.assert_close(transferred(frame).xy, source(frame).xy)
    with pytest.raises(ValueError, match="same training"):
        initialize_model(checkpoint, splits, "cpu", transfer=False)
    for crossed in (dict(training=[1], validation=[2]), dict(training=[3], validation=[4])):
        with pytest.raises(ValueError, match="both sides"):
            initialize_model(checkpoint, crossed, "cpu", transfer=True)
