import pytest
import torch

from embodied_project.strategies.grasp_vision.collect import reserve_scenes
from embodied_project.strategies.grasp_vision.model import GraspVision, load_model, save_model


def test_front_planner_uses_the_trained_front_prediction_after_reload(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(91)
    model = GraspVision().eval()
    front, wrist = torch.randint(256, (2, 2, 3, 96, 128), dtype=torch.uint8)
    q = torch.randn(2, 6)
    front_before, relative_before, visible_before = model.predict(front, wrist, q)
    path = tmp_path / "metric.pt"
    save_model(model, path, split_seeds={"training": [1], "validation": [2]},
               detector_sha256="test", epoch=1, selection_score_mm=12.0)
    restored = load_model(path)
    front_after, relative_after, visible_after = restored.predict(front, wrist, q)
    torch.testing.assert_close(restored.predict_front(front), front_before)
    torch.testing.assert_close(front_after, front_before)
    torch.testing.assert_close(relative_after, relative_before)
    torch.testing.assert_close(visible_after, visible_before)


def test_scene_identity_is_shared_across_capture_modes_and_splits(tmp_path):
    reserve_scenes(tmp_path, [10, 11], "training", "trajectory")
    reserve_scenes(tmp_path, [10], "training", "trajectory")
    with pytest.raises(ValueError):
        reserve_scenes(tmp_path, [10], "blind", "trajectory")
    with pytest.raises(ValueError):
        reserve_scenes(tmp_path, [11], "training", "initial-only")
