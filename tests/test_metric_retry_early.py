from collections import deque
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

import embodied_project.controllers.grasp_retry.policy as policy
import embodied_project.controllers.grasp_retry.evidence as visual_lift


def reading(pad,cube,visible=.99,xy=0.):
    return dict(pad=np.array([.20,-.18,pad]),cube=np.array([.20,-.18,cube]),
                front=np.array([.20+xy,-.18]),visibility=visible)


class EarlyLiftEvidenceTests(TestCase):
    def test_miss_requires_two_visible_independent_frames_after_measured_lift(self):
        evidence=visual_lift.Evidence()
        self.assertFalse(evidence.update(0,reading(.015,.015))[0])
        self.assertFalse(evidence.update(6,reading(.040,.017))[0])
        self.assertFalse(evidence.update(8,reading(.045,.017,visible=.4))[0])
        self.assertFalse(evidence.update(10,reading(.048,.017))[0])
        self.assertTrue(evidence.update(12,reading(.052,.018))[0])

    def test_carried_occluded_and_disagreeing_views_preserve_the_grasp(self):
        for held,clear,agreement in ((True,True,True),(False,False,True),(False,True,False)):
            evidence=visual_lift.Evidence()
            evidence.update(0,reading(.015,.015))
            for t in (6,8,10,12):
                raised=.018+.004*t
                positive,_=evidence.update(t,reading(raised,raised if held else .015,.99 if clear else .2,
                                                     0. if agreement else .04))
                self.assertFalse(positive)
        evidence=visual_lift.Evidence()
        evidence.update(0,reading(.015,.015,visible=.2))
        for t in (4,6,8,10):
            positive,event=evidence.update(t,reading(.045,.015))
            self.assertFalse(positive)
            self.assertFalse(event["reference"])

    def test_separate_front_cube_needs_a_clear_stationary_reference_and_absent_wrist(self):
        def separated(z,*,distance=.080,peak=.99,visible=.01):
            return dict(reading(z,.015,visible=visible,xy=distance),front_mask_peak=peak,front_mask_equivalent_pixels=18.)
        for entry,raised,expected in (
                (separated(.016),separated(.052),True),
                (separated(.016,peak=.40),separated(.052),False),
                (separated(.016),separated(.052,peak=.40),False),
                (separated(.016),separated(.052,visible=.35),False),
                (separated(.016),separated(.052,distance=.105),False),
                (separated(.016),separated(.020),False),
                (separated(.016,distance=.015),separated(.052),False)):
            evidence=visual_lift.evidence_for()
            self.assertFalse(evidence.update(0,entry)[0])
            self.assertFalse(evidence.update(6,raised)[0])
            triggered,row=evidence.update(8,raised)
            self.assertEqual(triggered,expected)
            self.assertEqual(row["reason"],"stationary_cube_outside_jaws" if expected else None)
        old=visual_lift.evidence_for(visual_lift.fingerprint(legacy=True))
        self.assertIs(type(old),visual_lift.Evidence)
        with self.assertRaises(ValueError):
            visual_lift.evidence_for("changed")

    def test_actual_command_stays_on_original_clock_and_recurrent_state_restarts(self):
        class Frozen:
            def __init__(self):
                self.sensor=SimpleNamespace(task="stack")
                self.planner=SimpleNamespace(demo=SimpleNamespace(phases=[(20,)]*7))
                self.planner.retry_grasp=lambda arm:setattr(self.planner,"motion_phase",(arm,0,0,20))
            def reset(self):
                self.planner.motion_phase=("right",3,0,26)
                self.frames=deque([8])
                self.diagnostics={}
                self._observation=self.active=None
                self.last_action=object()
                self.steps=0
            @property
            def required_cameras(self):
                return ("front",) if self.planner.motion_phase[1]==0 else ()
            def prepare(self,obs):
                assert self._observation is None
                self._observation=obs
                self.steps+=1
                return None
            def act(self,obs,action=None):
                assert obs is self._observation
                self._observation=None
                return self.steps
        b=Frozen()
        self.assertIs(policy.attach_monitor(b,root=".",task="stack"),b)
        with self.assertRaises(ValueError):
            policy.attach_monitor(b,root=".",task="sort",mode="visual_lift")
        w=policy.attach_monitor(b,root=".",task="stack",mode="visual_lift")
        self.assertIs(policy.attach_monitor(w,root=".",task="stack",mode="visual_lift"),w)
        self.assertEqual(w.diagnostics["retry_monitor"]["rule_sha256"],visual_lift.fingerprint())
        w.evidence.observe=lambda sensor,obs,tick,right: w.evidence.update(tick,reading(.015 if tick==0 else .055,.017))
        def run():
            obs=dict(images={name:np.zeros((1,1,3),np.uint8) for name in w.required_cameras},joint_position=np.zeros((2,6)))
            w.prepare(obs)
            w.prepare(obs)
            w.act(obs)
        for t in (0,6,8):
            b.planner.motion_phase=("right",3,t,26)
            run()
        self.assertEqual((len(b.frames),w.pending,b.steps,w.clock),(1,True,3,3))
        self.assertEqual(w.planner.motion_phase,("right",0,0,20))
        self.assertEqual(b.planner.motion_phase,("right",3,8,26))
        run()
        self.assertEqual((len(b.frames),w.retried,w.last_action,b.steps,w.clock),(0,True,None,4,4))
        b.planner.motion_phase=("right",3,10,26)
        self.assertIsNone(w.monitor_tick())
        self.assertEqual(w.diagnostics["retry_monitor"]["decision_tick"],8)
