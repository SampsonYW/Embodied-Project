import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


script = Path(__file__).resolve().parents[1]/"examples/diagnose_entry_target.py"
spec = importlib.util.spec_from_file_location("diagnose_entry_target",script)
experiment=importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def test_entry_target_goes_to_active_arm_and_keeps_planner_and_recurrence_contract():
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out=torch.nn.Parameter(torch.tensor([.2,.1,-.1,.15,0.,.25]))

        def forward(self, x):
            return self.out.expand(len(x),-1)

    class Base:
        task="stack"
        actor=Actor()
        origin=np.array([0.,0.,0.,.2,0.,.2],np.float32)
        planner=SimpleNamespace(command=None)

        def reset(self):
            self.diagnostics={}
            self.calls=0

        def prepare(self, obs):
            return SimpleNamespace(arm="right",window=np.zeros((4,48),np.float32),
                                   measured=np.array([.9,.3,.2,.5,0.,.7]))

        def act(self, obs, action):
            self.calls+=1
            np.testing.assert_array_equal(action,np.zeros(6))
            return np.zeros((2,6),np.float32)

    base=Base()
    scale=np.array([1.,1.5,1.,1.,1.,1.])
    policy=experiment.EntryTargetPolicy(base,scale)
    command=policy({})
    expected=np.clip(base.origin+scale*base.actor.out.detach().numpy(),policy.low,policy.high)
    np.testing.assert_allclose(command[1],expected)
    np.testing.assert_array_equal(command[0],0.)
    np.testing.assert_array_equal(base.planner.command,command)
    assert base.calls==1 and base.diagnostics["entry_target_actions"]==1
