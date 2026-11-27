import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.perception.estimators import PlanarPose
from embodied_project.policy import PolicyContext
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.grasp_vision import estimator
from embodied_project.strategies.neural_contact import checkpoint, plugin
from embodied_project.tasks import TASKS


def test_course_and_registry_keep_the_front_substitution_across_resets_and_preserve_the_outline_gate(tmp_path, monkeypatch):
    class Outline:
        cameras = ("front",)

        def estimate(self, observation, objects, diagnostics):
            if observation["images"]["front"][0, 0, 0] == 255:
                raise ValueError("outline gate")
            return {"red": PlanarPose(np.array([.20, -.12]), .37)}

    class Policy:
        required_cameras = ("front",)

        def __init__(self):
            self.planner = SimpleNamespace(estimator=Outline())
            self.reset()

        def reset(self):
            self.pose = None

        def __call__(self, observation):
            if self.pose is None:
                self.pose = self.planner.estimator.estimate(observation, ("red",), {})["red"]
            command = np.zeros((2, 6))
            command[1, :3] = [*self.pose.xy_m, self.pose.yaw_rad]
            return command

    calls = []

    class PixelHead(torch.nn.Module):
        def predict_front(self, front):
            assert front.shape == (1, 3, 96, 128) and front.dtype == torch.uint8
            calls.append(int(front[0, 0, 0, 0]))
            return front[:, :2, 0, 0].float()/1000

    monkeypatch.setattr(estimator, "load_model", lambda path, device: PixelHead())
    monkeypatch.setattr(checkpoint, "policy_module", lambda path: SimpleNamespace(load_policy=lambda *args, **kw: Policy()))
    actor, metric, calibration = (tmp_path / n for n in ("actor.pt", "metric.pt", "calibration.json"))
    torch.save({"vision_sha256": "original-detector"}, actor)
    metric.write_bytes(b"test metric model")
    layout = TASKS["lift"]
    calibration.write_text(json.dumps(dict(joint_fields=layout.joint_fields, scale=[1]*6, offset=[0]*6)), encoding="utf-8")
    kwargs = dict(artifact=actor, calibration=calibration, device="cpu", root=tmp_path)
    deployed = plugin.course_policy("lift", **kwargs, metric_front=metric)
    original = plugin.course_policy("lift", **kwargs)

    def observation(intensity):
        image = np.full((96, 128, 3), [intensity, 51, 10], np.uint8)
        return {"state": {"right_arm": np.zeros(6)}, "images": {layout.course_camera(c): image for c in layout.cameras}}

    for value in (31, 71):
        deployed.reset()
        np.testing.assert_allclose(deployed.get_action(observation(value))[0, :3], [value/1000, .051, .37])
    np.testing.assert_allclose(original.get_action(observation(20))[0, :3], [.20, -.12, .37])
    deployed.reset()
    with pytest.raises(ValueError, match="outline gate"):
        deployed.get_action(observation(255))
    assert calls == [31, 71]

    supplied = dict(artifact=actor.name, metric_front=metric.name, device="cpu")
    pinned = plugin.spec.configure("lift", supplied, tmp_path)
    assert (pinned["sha256"], pinned["vision_sha256"], pinned["metric_front_sha256"]) == (
        digest(actor), "original-detector", digest(metric))
    with pytest.raises(ValueError, match="Lift only"):
        plugin.spec.configure("stack", supplied, tmp_path)
    metric.write_bytes(b"changed metric model")
    with pytest.raises(ValueError, match="checkpoint has changed"):
        plugin.spec.build(PolicyContext("lift", root=tmp_path), pinned)
