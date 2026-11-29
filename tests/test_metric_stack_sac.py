import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from embodied_project.strategies.metric_stack import evaluate, policy, sac, sampler
from embodied_project.strategies.neural_contact.sac import actor_hash


class FakePolicy:
    def __init__(self):
        self.i = 0
        self.planner = SimpleNamespace(motion_phase=None)
        self.mode = "prefix"
        self.control_exhausted = self.release_started = self.forced_release = self.opened_by_vote = False
        self.diagnostics = {}

    def prepare(self,obs):
        if self.i in (1,2):
            self.mode = "align"
            return SimpleNamespace(window=np.full((4,48),self.i,np.float32))

    def act(self,obs,action=None):
        self.last_action = action
        self.i += 1
        if self.i>=3:
            self.mode = "release"
            self.release_started = self.control_exhausted = self.forced_release = True
        return np.zeros((2,6),dtype=np.float32)


class FakePhysics:
    def __init__(self,success):
        self.step_n = 0
        self.success = success

    def step(self,command):
        self.step_n += 1
        finished = self.step_n==7
        win = finished and self.success
        metrics = dict(success=win,stack_supported=win,robot_contact=False,stable=True)
        return {},float(win),win,finished and not win,metrics


class StackSacTests(unittest.TestCase):
    def collect_scripted_tail(self,success,policy_instance=None):
        actor = policy.LocalActor().eval()
        source = sampler.StackSampler.__new__(sampler.StackSampler)
        source.actor,source.version,source.device = actor,0,torch.device("cpu")
        source.stop_file = None
        source.policy = policy_instance or FakePolicy()
        source.env = SimpleNamespace(unwrapped=SimpleNamespace(max_episode_steps=7,red_cube=object()))
        source.pads = {"right":set()}
        source.gamma,source.shaping_weight=.9,0.
        source.reset = lambda _: (SimpleNamespace(actuator_seed=6),FakePhysics(success),{}, {})
        source.observation = lambda state,case: {}
        with patch.object(sampler,"contacting_pads",return_value=2),patch.object(sampler,"placement_geometry",return_value=(.02,.01,.04)):
            return source.collect((0,None,5,19,float("inf"),False))

    def test_terminal_returns_span_release_and_timeout_without_bootstrap(self):
        for success in (True,False):
            rows,summary = self.collect_scripted_tail(success)
            self.assertEqual(len(rows),2)
            np.testing.assert_array_equal(rows[0][3],rows[1][0])
            self.assertEqual(rows[0][-2:],(.9,1))
            self.assertEqual(rows[1][-2:],(0.,5))
            self.assertAlmostEqual(rows[1][2],float(success)*.9**4)
            self.assertEqual(summary["success"],success)
            self.assertEqual(summary["course_timeout"],not success)
            self.assertEqual(summary["final_transition_steps"],5)

    def test_stage_failure_is_absorbing_and_retains_executed_tail_rewards(self):
        class Aborting(FakePolicy):
            def act(self, obs, action=None):
                command = super().act(obs, action)
                if self.i == 5:
                    self.diagnostics["control_failure"] = "alignment_unconfirmed"
                return command
        rows, summary = self.collect_scripted_tail(False, Aborting())
        self.assertEqual(rows[-1][-2:], (0., 3))
        self.assertEqual(summary["steps"], 5)
        self.assertTrue(summary["terminated"])
        self.assertFalse(summary["course_timeout"])

    def test_four_action_replay_and_actor_critics_really_update(self):
        torch.manual_seed(51)
        torch.set_num_threads(1)
        actor = policy.LocalActor()
        learner = sac.Learner(actor,.001,.01,.02,0.)
        before = actor_hash(actor)
        q_before = [p.detach().clone() for p in learner.q.parameters()]
        buffer = sac.Replay(8)
        rng = np.random.default_rng(4)
        for i in range(13):
            w = rng.normal(size=(4,48)).astype(np.float32)
            buffer.add([(w,np.array([.2,.3,0.,0.],np.float32),i/13,w,.9,1)])
        batch = buffer.sample(rng,8,"cpu")
        self.assertEqual(batch[1].shape,(8,4))
        loss = learner.update(batch,None)
        self.assertTrue(bool(torch.isfinite(loss).all()))
        self.assertNotEqual(actor_hash(actor),before)
        self.assertTrue(any(not torch.equal(x,y) for x,y in zip(q_before,learner.q.parameters(),strict=True)))
        action,logp=actor.sample(batch[0])
        self.assertTrue(bool(torch.isfinite(logp).all()))
        self.assertTrue(bool((torch.linalg.vector_norm(action[:,:3],dim=1)<=1.00001).all()))

    def test_full_task_rate_includes_prefix_and_load_failures(self):
        common = dict(first_refinement=None,lift_handoff=None,final_supported=False,final_stable=True,
                      final_robot_contact=False,release_by_vote=False,forced_release=False,decisions=0,success=False)
        won = dict(common,first_refinement={"verified_loaded":True},lift_handoff={"two_finger_held":True},
                   decisions=12,success=True,final_supported=True)
        counts = evaluate.rates([common,common,won])
        self.assertEqual(counts["layouts"],3)
        self.assertAlmostEqual(counts["rate"],1/3)
        self.assertEqual(counts["success_given_loaded"],1.)

    def test_online_demonstration_penalty_matches_the_imitation_release_boundary(self):
        from embodied_project.strategies.metric_stack.supervision import action_loss

        torch.manual_seed(15)
        windows = torch.randn(8, policy.HISTORY, policy.FRAME_SIZE)
        target = torch.zeros(8, 4)
        target[:, 3] = -1
        target[:2, 3] = 1
        learner = sac.Learner(policy.LocalActor(), .001, .01, .02, .25)
        expected = action_loss(learner.actor, windows, target, .25).detach()
        batch = (windows, torch.zeros_like(target), torch.zeros(8), windows, torch.zeros(8))
        result = learner.update(batch, (windows, target), demo_positive=.25)
        torch.testing.assert_close(result[2], expected)

    def test_trainer_publishes_and_resumes_the_four_dimensional_full_state(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            prefix,vision,bc = root/"prefix.pt",root/"vision.json",root/"bc.pt"
            prefix.write_bytes(b"prefix")
            vision.write_bytes(b"vision")
            (root/"protocol.json").write_text("{}")
            from embodied_project.policy.artifacts import digest
            policy.save_actor(bc,policy.LocalActor(),prefix=prefix,vision=vision,prefix_sha256=digest(prefix),
                              vision_sha256=digest(vision),stage="metric_stack_physical_bc")
            args = SimpleNamespace(root=root,bc=bc,output=root/"first",data=None,seconds=None,workers=1,seed=11,
                seed_start=48,seed_span=300,device="cpu",collector_device="cpu",batch_size=2,warmup=2,replay_capacity=12,
                updates_per_decision=.5,action_noise=.003,shaping_weight=.5,bc_weight=0.,learning_rate=.001,
                initial_alpha=.02,tau=.02,gamma=.997,checkpoint_interval=300.,stop_file=root/"stop",
                resume_training_state=None,allow_schedule_change=False,exclude_protocol=[])
            class Pool:
                def __init__(self,*_,**kwargs):
                    self.round=0
                def __enter__(self):
                    return self
                def __exit__(self,*_):
                    return False
                def map(self,func,jobs):
                    self.round+=1
                    if self.round==2:
                        args.stop_file.touch()
                    batched=[]
                    for _,_,seed,*_ in jobs:
                        window=np.full((4,48),seed/100.,np.float32)
                        rows=[(window,np.zeros(4,np.float32),.3,window,.9,1),
                              (window,np.zeros(4,np.float32),1.,window,0.,9)]
                        batched.append((rows,dict(seed=seed,steps=10,decisions=2,success=True,partial=False)))
                    return batched
            with (patch.object(sac,"ProcessPoolExecutor",Pool),patch.object(sac,"excluded_layouts",return_value=(set(),set(),{})),
                  patch.object(sac,"dependencies",return_value={"prefix":prefix,"vision":vision,"alignment":None})):
                first=json.loads(sac.train(args).read_bytes())
                self.assertEqual(first["optimizer_updates"],1)
                self.assertTrue(first["parameters_changed"])
                saved=root/"first"/"training-state.json"
                self.assertEqual(json.loads(saved.read_bytes())["replay_size"],4)
                args.output=root/"second"
                args.resume_training_state=saved
                args.stop_file.unlink()
                second=json.loads(sac.train(args).read_bytes())
                self.assertEqual(second["checkpoints"]["initial"]["weights_sha256"],first["checkpoints"]["final"]["weights_sha256"])
                self.assertEqual(second["replay_size"],8)
                self.assertGreater(second["lifetime"]["optimizer_updates"],first["optimizer_updates"])


if __name__=="__main__":
    unittest.main()
