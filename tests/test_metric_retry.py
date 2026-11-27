from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from embodied_project.strategies.metric_retry import model, policy, train


class MonitorDataTests(unittest.TestCase):
    def test_lift_early_win_and_stack_grasp_labels_do_not_confuse_place_failure(self):
        with TemporaryDirectory() as directory:
            p=Path(directory)/"scene.npz"
            common=dict(split="training",seed=np.full(4,41),phase=[3,3,3,4],phase_tick=[0,12,25,0],
                        step=[66,78,91,92],front=np.zeros((4,3,96,128),np.uint8))
            legacy=dict(format="lift_grasp_rgb_supervision_v1",contacts=np.zeros(4),cube_world=np.tile([.22,-.2,.015],(4,1)),
                        q=np.zeros((4,6)),wrist=common["front"],episode_success=0,**common)
            np.savez(p,**legacy)
            row,_=train.unpack(p,"lift","training")
            self.assertEqual((row["label"],row["has_final"]),("clear_miss",True))
            early={k:(np.asarray(v)[:2] if np.asarray(v).ndim and len(np.asarray(v))==4 else v) for k,v in legacy.items()}
            early["episode_success"]=1
            np.savez(p,**early)
            row,images=train.unpack(p,"lift","training")
            self.assertEqual((row["label"],row["has_final"],len(images[0])),("held_or_course_win",False,2))
            multi=dict(common,format="metric_contact_rgb_supervision_v1",task="stack",arms=["right"],colors=["red","green"],
                       contacts=np.tile([[[2,0]]],(4,1,1)),cube_bottom_m=np.tile([[.06,0]],(4,1)),
                       wrist=common["front"][:,None],q=np.zeros((4,1,6)),episode_success=0)
            np.savez(p,**multi)
            row,images=train.unpack(p,"stack","training")
            self.assertEqual(row["label"],"held_or_course_win")
            self.assertEqual(images[0].shape,(3,96,128,3))
            multi["contacts"]=np.zeros((4,1,2))
            multi["cube_bottom_m"]=np.zeros((4,2))
            multi["episode_success"]=1
            np.savez(p,**multi)
            row,_=train.unpack(p,"stack","training")
            self.assertEqual(row["label"],"uncertain")

    def test_false_retry_ties_uncertainty_and_late_denominators(self):
        threshold=train.threshold_for([.8,.8,.3],.02)
        self.assertGreater(threshold,.8)
        self.assertGreater(train.wilson_upper(0,16),.02)
        rec=lambda seed,label,e,f:dict(seed=seed,label=label,early_score=e,final_score=f)
        rows=[rec(1,"held_or_course_win",.91,None),rec(2,"held_or_course_win",.82,.9),rec(3,"clear_miss",.95,.9)]
        stats=train.stats(rows,.8)
        self.assertEqual(stats["protected"]["rate"],.5)
        self.assertEqual(stats["protected"]["rate_given_late_exposure"],1.)
        self.assertEqual(stats["clear_miss"]["triggered_seeds"],[3])

    def test_readout_exposes_only_rgb_features_and_joint_measurements(self):
        class Sensor:
            legacy_lift=True
            def encode_views(self,batch):
                n=len(batch)
                return SimpleNamespace(context=torch.ones(n,5,6,8),red=torch.ones(n,7))
            def front_encoded(self,view,colors):
                return {"red":torch.zeros(len(view.red),2)}
            def wrist_encoded(self,view,q,arm):
                return {"red":(torch.zeros(len(q),3),torch.ones(len(q)))}
        rgb=np.zeros((2,96,128,3),np.uint8)
        x=model.encode(Sensor(),rgb,rgb,np.ones((2,6),np.float32))
        self.assertEqual(x.shape,(2,50))
        features=model.example(x[0],x[1],12)
        self.assertEqual(features.shape,(101,))
        np.testing.assert_array_equal(features[50:100],np.zeros(50))


class Planner:
    def __init__(self):
        self.calls=0
        self.motions=[SimpleNamespace(steps=i) for i in (24,22,20,26)]
        self.demo=SimpleNamespace(phases=[(None,None,None,i) for i in (28,25,25,26,30,26,15)])
    def retry_grasp(self,arm):
        self.calls+=1
        self.motion_phase=("right",0,0,24)


class Base:
    def __init__(self):
        self.planner=Planner()
        self.diagnostics={}
        self.seen=[]
    def reset(self):
        self.planner.motion_phase=("right",3,0,26)
        self.seen.clear()
        self.consumed=0
        self.pending=None
        self.last_action=None
    @property
    def required_cameras(self):
        return ("front",) if self.planner.motion_phase[1]==0 else ()
    def prepare(self,observation):
        if self.pending is not None and self.pending is not observation:
            raise ValueError("Duplicate planner tick")
        self.pending=observation
    def act(self,observation,action=None):
        assert self.pending is observation
        self.pending=None
        self.seen.append(tuple(observation["images"]))
        self.consumed+=1
        if self.planner.motion_phase[2]==25:
            self.planner.motion_phase=("right",4,0,30)
        return np.full((2,6),self.consumed,np.float32)


class RetryTests(unittest.TestCase):
    def setup_control(self,early=.95,late=.9,horizon=200,task="lift"):
        raw=Base()
        counter=[]
        if task=="stack":
            raw.prefix=SimpleNamespace()
            raw.mode="prefix"
            raw.observer=SimpleNamespace(reset=lambda:counter.append("clear"))
            raw.sensed=raw.attachment=object()
        head=SimpleNamespace(probability=lambda a,b,t:early if t==12 else late)
        wrapper=policy.RetryPolicy(raw,None,head,dict(task=task,threshold=.8,enabled=True),horizon)
        return wrapper,raw,counter

    def step(self,wrapper,tick=None):
        if tick is not None:
            wrapper.planner.motion_phase=("right",3,tick,26)
        obs=dict(images={name:np.zeros((96,128,3),np.uint8) for name in wrapper.required_cameras},
                 joint_position=np.zeros((2,6),np.float32))
        wrapper.prepare(obs)
        return wrapper.act(obs)

    @patch.object(model,"encode",side_effect=lambda *args:np.zeros((1,50),np.float32))
    def test_two_votes_finish_original_lift_then_retry_once_and_reset_attachment(self,encode):
        wrapper,raw,counter=self.setup_control(task="stack",horizon=400)
        for tick in (0,12,25):
            result=self.step(wrapper,tick)
        self.assertTrue(wrapper.pending)
        self.assertFalse(wrapper.retried)
        self.assertEqual(raw.planner.calls,0)
        self.assertEqual(raw.seen,[(),(),()])
        self.assertTrue(np.all(result==3))
        self.assertIn("front",wrapper.required_cameras)
        self.step(wrapper)
        self.assertEqual((raw.planner.calls,wrapper.retried,counter),(1,True,["clear"]))
        self.assertIsNone(raw.attachment)
        self.assertEqual(raw.seen[-1],("front",))
        for tick in (0,12,25):
            self.step(wrapper,tick)
        self.assertEqual((encode.call_count,raw.planner.calls),(3,1))
        wrapper.reset()
        self.assertFalse(wrapper.retried)

    @patch.object(model,"encode",return_value=np.zeros((1,50),np.float32))
    def test_single_positive_or_short_budget_preserves_all_original_commands(self,_):
        for first,last,horizon in ((.1,.99,200),(.99,.1,200),(.99,.99,95)):
            w,base,_=self.setup_control(first,last,horizon)
            for tick in (0,12,25):
                self.step(w,tick)
            self.assertEqual(base.consumed,3)
            self.assertFalse(w.pending)
            self.assertFalse(w.retried)


if __name__=="__main__":
    unittest.main()
