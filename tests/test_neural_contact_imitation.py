from argparse import Namespace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.strategies.neural_contact import imitation as bc
from embodied_project.strategies.neural_contact.model import frame, load_actor, window
from embodied_project.tasks import TASKS


def test_real_window_interface_sensor_cadence_target_causality_and_skill_reset(monkeypatch):
    class Data:
        layout = TASKS["stack"]

        def __init__(self, changed=False):
            self.changed = changed
            self.reads = []

        def read_joints(self, episode):
            measured = np.arange(10, dtype=np.float32)[:,None]*.01 + np.ones((10,6))*4
            target = measured + np.array([.064, 0., 0., 0., 0., 1.])
            if self.changed:
                target[3:,0] += .08
            return np.arange(10)/20, measured*4, target*4

        def synchronized_frames_at(self, episode, cameras, ticks):
            self.reads.extend(ticks.tolist())
            for t in ticks:
                yield t,{cam:np.full((8,8,3), int(t)+60*k, np.uint8) for k,cam in enumerate(cameras)}

    def measure(rgb):
        out = np.zeros((len(rgb),2,2,7), dtype=np.float32)
        out[:,:,0,0] = rgb[:,:,0,0,0]
        return out

    monkeypatch.setattr(bc, "contact_segments", lambda g, t:{1:(1,2), 2:(2,3), 3:(3,4), 5:(6,7), 6:(7,8)})
    first, changed = Data(), Data(True)
    cal, detector = SimpleNamespace(scale=[4.]*6), SimpleNamespace(measure=measure)
    a = bc.pack(bc.episode_rows(first, 4, cal, detector, 2))
    b = bc.pack(bc.episode_rows(changed, 4, cal, detector, 2))
    assert first.reads == [1,3,6,8]
    assert a["obs"].shape == (7,4,48)
    assert a["tick"].tolist() == [0,1,2,3,0,1,2]
    np.testing.assert_array_equal(a["obs"][:3], b["obs"][:3])
    assert a["actions"][2,0] != b["actions"][2,0] and not np.array_equal(a["obs"][3], b["obs"][3])
    for index in (0,4):
        np.testing.assert_array_equal(a["obs"][index], np.repeat(a["obs"][index,:1],4,axis=0))
        assert not a["obs"][index,-1,28:40].any()
    assert a["obs"][:4,-1,0].tolist() == [1,1,3,3]
    assert a["obs"][:4,-1,14].tolist() == [61,61,63,63]
    assert a["actions"][0,-1] == 1. and a["delta_rad"][0,-1] == pytest.approx(1.)
    bc.validate_split(a, {4}, "stack")
    with pytest.raises(ValueError, match="trajectory split"):
        bc.validate_split(a, {5}, "stack")


def test_actor_fit_source_accounting_parent_and_repeatable_cache(tmp_path, monkeypatch):
    root = tmp_path
    planner = root/"configs/policies/stack.json"
    planner.parent.mkdir(parents=True)
    planner.write_text("{}")
    vision = root/"vision.pt"
    vision.write_bytes(b"detector")
    cache = root/"real_features.npz"
    cache.write_bytes(b"identified cached features")
    arrays = {}
    for part, ids in (("train",[10,11]), ("validation",[20])):
        rows = []
        for e in ids:
            for t in range(6):
                f = frame(np.zeros((2,2,7)), np.zeros(6), np.zeros(6), np.zeros(6), "stack", "right", "pick", t)
                y = np.full(6, .12, dtype=np.float32)
                rows.append((window([f]), y, y*bc.ACTION_LIMITS, e, 0, 0, t))
        arrays[part] = bc.pack(rows)
    meta = dict(dataset_splits={"train":[10,11],"validation":[20],"test":[30]}, vision_sha256=bc.digest(vision))
    monkeypatch.setattr(bc, "load_or_extract", lambda *a:(arrays,meta,cache))
    common = dict(root=root, task="stack", seed=17, vision=vision, calibration=None, dataset=None, device="cpu",
                  camera_stride=2, epochs=2, batch_size=8, learning_rate=.001, sim_fraction=.5, reuse_features=cache,
                  cache_only=False)
    pure = bc.fit(Namespace(**common, output=root/"pure", initial=None, sim_features=None))
    a, receipt = load_actor(pure, task="stack", vision_sha256=bc.digest(vision))
    report = json.loads(pure.with_name("fit.json").read_bytes())
    assert report["source_ticks"] == {"real":{"train":12,"validation":6}}
    assert report["parameters"] > 300_000 and report["bc_optimized_parameters"] > 300_000
    assert receipt["camera_stride"] == 2 and receipt["parent_sha256"] == bc.digest(pure.with_name("initial.pt"))
    assert a(torch.from_numpy(arrays["validation"]["obs"])).shape == (6,6)
    assert report["real"]["validation"]["all"]["time_template_mae_rad"] == pytest.approx(0., abs=1e-6)
    sim = root/"sim.npz"
    np.savez(sim, windows=arrays["train"]["obs"], actions=arrays["train"]["actions"], task="stack",
             camera_stride=2, vision_sha256=bc.digest(vision))
    adapted = bc.fit(Namespace(**common, output=root/"mixed", initial=pure, sim_features=sim))
    _, receipt2 = load_actor(adapted)
    report2 = json.loads(adapted.with_name("fit.json").read_bytes())
    assert receipt2["parent_sha256"] == bc.digest(pure)
    assert report2["sampled_training_ticks"] == {"real":24,"simulation":24}
    assert report2["selected_validation_normalized_mae"].keys() == {"real"}
    with pytest.raises(ValueError, match="different camera_stride"):
        bc.simulation_arrays(sim, "stack", 1, bc.digest(vision))
