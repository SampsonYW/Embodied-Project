import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from embodied_project.strategies.neural_contact.model import frame, window


script = Path(__file__).resolve().parents[1]/"examples/diagnose_neural_feedback.py"
spec = importlib.util.spec_from_file_location("diagnose_neural_feedback", script)
diagnosis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnosis)


def test_recursive_experiment_replaces_all_four_action_frames_and_resets_between_skills():
    class Actor(torch.nn.Module):
        def forward(self, x):
            return .1 + .5*x[:,:,diagnosis.PREVIOUS].mean(dim=1)

    windows, labels, truth = [], [], []
    for skill, length in (("pick",7),("place",5)):
        frames, issued = [], []
        previous = np.zeros(6, np.float32)
        for t in range(length):
            frames.append(frame(np.zeros((2,2,7)), np.zeros(6), np.zeros(6), previous,
                                "stack","right",skill,t))
            windows.append(window(frames))
            previous = np.full(6, .8 if t % 2 else -.5, dtype=np.float32)
            labels.append(previous)
            model_past = [issued[k-1] if k > 0 else 0. for k in (max(0,t-i) for i in (3,2,1,0))]
            issued.append(.1+.5*np.mean(model_past))
        truth.extend(issued)
    x,y = np.stack(windows),np.stack(labels)
    contract = diagnosis.sequence_contract(x,y)
    result = diagnosis.feedback_actions(Actor(),x,contract,"cpu")
    np.testing.assert_allclose(result["self_history"],np.broadcast_to(np.array(truth)[:,None],y.shape),atol=1e-6)
    assert not np.allclose(result["self_history"][2],result["teacher_forced"][2])
    assert not result["copy_previous_demo"][[0,7]].any()
    contaminated = x.copy()
    contaminated[3,-1,diagnosis.PREVIOUS] = y[3]
    with pytest.raises(AssertionError):
        diagnosis.sequence_contract(contaminated,y)
