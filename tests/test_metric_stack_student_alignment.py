import numpy as np
import torch
from types import SimpleNamespace

from embodied_project.strategies.metric_contact.stack_alignment_vision import Inputs
from embodied_project.strategies.metric_stack import student_alignment_collect as collect
from embodied_project.strategies.metric_stack import student_alignment_fit as fit


def test_native_layouts_and_scene_selection_stay_disjoint():
    seeds=collect.layout_seeds(714300000,24)
    assert len(set(seeds))==24 and [s%3 for s in seeds]==[2,2,2,0]*6
    assert {s%3 for s in collect.layout_seeds(714300000,24,"full")}=={0,1,2}
    train,tune=fit.split_training(seeds,np.random.default_rng(6))
    assert not set(train)&set(tune) and sorted(train+tune)==seeds
    assert not set(seeds)&set(collect.layout_seeds(717300000,24))


def test_live_activation_is_consumed_once_without_changing_predictions():
    capture=collect.CapturedHead()
    x=Inputs(torch.zeros(1,2,dtype=torch.float16),torch.ones(1,2,dtype=torch.float16),
             torch.ones(1,3),torch.zeros(1,3))
    predicted=torch.tensor([[.005,-.004,.001]])
    assert capture(None,(x,),(predicted,torch.zeros(1))) is None
    snap=capture.pop()
    assert capture.pop() is None and snap["head_front"].dtype==np.float16
    np.testing.assert_array_equal(snap["old_xyz"],predicted[0].numpy())
    assert snap["old_ready_probability"]==.5


def test_real_observe_parameters_survive_same_action_grasp_retry_reset():
    class SensorHead(torch.nn.Module):
        def forward(self,x):
            return x.base,torch.zeros(1)

    inputs=Inputs(torch.zeros(1,2,dtype=torch.float16),torch.zeros(1,2,dtype=torch.float16),
                  torch.zeros(1,3),torch.zeros(1,3))
    observer=SimpleNamespace(head=SensorHead())
    observer.observe=lambda *args,**kwargs:observer.head(inputs)
    active=SimpleNamespace(observer=observer,mode="prefix",release_step=0)
    front,wrist=np.zeros((2,2,3),np.uint8),np.ones((2,2,3),np.uint8)
    q=np.zeros(6,np.float32)
    with collect.watch_observer(active) as recorder:
        observer.observe(front,wrist,q,3,20,step=98)
        observer.phase,observer.tick,observer.clock=None,None,-1
        image1,image2,recorded_q,phase,tick,clock,mode=recorder.pop()["source_call"]
    assert image1 is front and image2 is wrist and (phase,tick,clock,mode)==(3,20,98,"prefix")
    np.testing.assert_array_equal(q,recorded_q)


def test_calibration_splits_opening_and_precision_geometry():
    target=np.array([[.005,0.,0.],[.008,0.,0.],[.009,0.,0.]],np.float32)
    m=dict(target=target,seed=np.array([2,2,5]),ready=np.array([1,0,0]),strength=np.ones(3),
           phase=np.array([6,7,7]),tick=np.array([9,0,1]))
    estimate=np.array([[.005,0.,0.],[.004,0.,0.],[.006,0.,0.]],np.float32)
    result=fit.geometry_metrics(m,estimate,np.array([.8,.75,.45]))
    opening=result["groups"]["opening"]
    assert opening["xy_mm"]["scenes"]==2 and np.isclose(opening["xy_mm"]["median_mm"],3.5)
    assert opening["geometric_false_ready"]==1 and opening["ready"]["fp"]==1
    assert result["groups"]["preopen"]["xy_mm"]["frames"]==1


def test_weights_preserve_layout_presence_when_tick_counts_differ():
    seed=np.array([2,2,2,5])
    weights=fit.mass_by_scene(seed,[(1.,np.ones(4,bool))])
    assert np.isclose(weights[seed==2].sum(),weights[seed==5].sum())
    assert collect.pack([])["head_front"].shape==(0,197,6,8)
