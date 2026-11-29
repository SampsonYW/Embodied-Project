"""Wrap a frozen Lift/Stack controller with at most one RGB-confirmed, budgeted grasp retry."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from embodied_project.policy.observations import camera_observation
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.metric_contact import FORMAT as COARSE
from embodied_project.strategies.metric_stack import FORMAT as FINE
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import FORMAT, TASKS, model, visual_lift


HORIZONS = {"lift":200,"stack":400}


def ref(root,path):
    path=Path(path).resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def reserve_steps(planner,task,precision):
    if task=="lift":
        return sum(m.steps for m in planner.motions)+5
    phases=planner.demo.phases
    if precision:
        from embodied_project.strategies.metric_stack import policy as fine
        return sum(p[-1] for p in phases[:6])+fine.MAX_TICKS+fine.OPEN_TICKS+8
    return sum(p[-1] for p in phases)+8


class _RetryStart:
    """Show the next physical phase before prepare() receives the new live observation."""
    def __init__(self,planner,phase):
        self.planner,self.motion_phase=planner,phase

    def __getattr__(self,name):
        return getattr(self.planner,name)


class RetryPolicy:
    # The RL samplers read the actual frozen controller's state, including its placement phase.
    _STATE = frozenset(("mode","prefix","observer","control_exhausted","release_started","opened_by_vote",
                       "forced_release","local_steps","release_step","last_nominal","last_decision","actor",
                       "camera_stride","sampling_phase","release_verification","verify_placement"))

    def __getattr__(self,name):
        if name in self._STATE:
            value=getattr(self.base,name)
            if name=="sampling_phase" and self.pending:
                return lambda: self._next_phase.motion_phase[1:3]
            return value
        raise AttributeError(name)

    def __init__(self,base,sensor,monitor,receipt,horizon,*,evidence=None):
        self.base,self.sensor,self.monitor = base,sensor,monitor
        self.task,self.threshold,self.enabled,self.horizon = receipt["task"],receipt.get("threshold"),receipt["enabled"],horizon
        self.evidence=evidence
        self.monitor_sha256=(visual_lift.fingerprint(legacy=type(evidence) is visual_lift.Evidence)
                             if evidence is not None else receipt.get("monitor_sha256"))
        self.precision = hasattr(base,"observer") and hasattr(base,"prefix")
        self.reset()

    def reset(self):
        self.base.reset()
        self.clock=0
        self.entry=self.early=self.final=None
        self.pending=self.retried=self.finished_check=False
        self._observation=self._inner=self._decision=None
        self._schedule=False
        self.events={}
        if self.evidence is not None:
            self.evidence.reset()
            self.events=dict(mode="visual_lift",rule_sha256=self.monitor_sha256,visual_checks=[])

    @property
    def diagnostics(self):
        return dict(self.base.diagnostics,retry_enabled=self.enabled,retry_issued=self.retried,
                    retry_pending=self.pending,retry_monitor=dict(self.events))

    @property
    def planner(self):
        # Both samplers read motion_phase before policy.prepare(). The next live command will
        # be the replan, even if the previous lift command advanced the unwrapped planner to 4.
        return self._next_phase if self.pending else self.base.planner

    def monitor_tick(self):
        if not self.enabled or self.retried or self.finished_check or self.pending:
            return None
        phase=self.planner.motion_phase
        if not phase or phase[0]!="right" or phase[1]!=3:
            return None
        if self.evidence is not None:
            return phase[2] if self.evidence.samples(phase[2],phase[3]) else None
        if phase[3]!=model.LIFT_PHASE_TICKS:
            raise ValueError("The frozen grasp's lift duration differs from monitor training")
        return phase[2] if phase[2] in (0,model.EARLY_TICK,phase[3]-1) else None

    @property
    def required_cameras(self):
        names=self.base.required_cameras
        if self.pending:
            # The retry will ask the original RGB planner for a fresh scene at this same tick.
            return tuple(dict.fromkeys((*names,"front")))
        if self.monitor_tick() is not None:
            return tuple(dict.fromkeys((*names,*model.CAMERAS)))
        return names

    def apply_retry(self):
        if self.precision:
            if self.base.mode!="prefix":
                raise ValueError("A retry cannot interrupt precision placement")
            self.base.observer.reset()
            for name in ("sensed","attachment","previous_q","previous_signal"):
                if hasattr(self.base,name):
                    setattr(self.base,name,None)
        # Rewind the planner only. Keep physical time, command references and action counts.
        # Remove pre-retry recurrent/visual history from both the coarse and fine actors.
        policies=(self.base,self.base.prefix) if self.precision else (self.base,)
        for policy in policies:
            if hasattr(policy,"frames"):
                policy.frames.clear()
            for name in ("active","entry","_objects","_decision","_observation","last_decision","last_action","last_nominal"):
                if hasattr(policy,name):
                    setattr(policy,name,None)
        self.planner.retry_grasp("right")
        self.pending=False
        self.retried=True
        self.events["retry_started_on_step"]=self.clock+1

    def read_monitor(self,obs,tick):
        if self.evidence is not None:
            positive,row=self.evidence.observe(self.sensor,obs,tick,ARM_INDEX["right"])
            self.events["visual_checks"].append(row)
            if positive or tick==self.planner.motion_phase[3]-1:
                self.finished_check=True
                self.schedule_retry(tick,positive)
            return
        images=obs["images"]
        frame=model.encode(self.sensor,np.asarray(images["front"])[None],np.asarray(images["right_wrist"])[None],
                           np.asarray(obs["joint_position"])[ARM_INDEX["right"]][None])[0]
        if tick==0:
            self.entry=frame
            self.events["observed_entry"]=True
            return
        if self.entry is None:
            self.events["incomplete_phase_history"]=True
            return
        prob=self.monitor.probability(self.entry,frame,tick)
        if tick==model.EARLY_TICK:
            self.early=prob
            self.events["early_miss_probability"]=prob
            return
        self.final=prob
        self.finished_check=True
        positive=self.early is not None and min(self.early,self.final)>=self.threshold
        self.events.update(final_miss_probability=prob,threshold=self.threshold,both_positive=bool(positive))
        self.schedule_retry(tick,positive)

    def schedule_retry(self,tick,positive):
        reserve=reserve_steps(self.planner,self.task,self.precision)
        available=self.horizon-self.clock-1
        self._schedule=bool(positive and reserve<=available)
        if self._schedule:
            planner=self.base.planner
            duration=planner.motions[0].steps if self.task=="lift" else planner.demo.phases[0][-1]
            self._next_phase=_RetryStart(planner,("right",0,0,duration))
        self.events.update(decision_tick=tick,required_retry_steps=reserve,remaining_after_lift=available,
                           budget_blocked=bool(positive and reserve>available),miss_confirmed=bool(positive))

    def prepare(self,obs):
        if obs is self._observation:
            return self._decision
        if self._observation is not None:
            raise ValueError("Consume the prepared frozen command before another observation")
        if self.pending:
            self.apply_retry()
        tick=self.monitor_tick()
        if tick is not None:
            self.read_monitor(obs,tick)
        cameras=self.base.required_cameras
        self._inner=camera_observation(obs,{name:obs["images"][name] for name in cameras})
        self._observation=obs
        self._decision=self.base.prepare(self._inner)
        return self._decision

    def act(self,obs,action=None):
        self.prepare(obs)
        command=self.base.act(self._inner,action=action)
        self.clock+=1
        self._observation=self._inner=self._decision=None
        # Finish the original physical lift command. A successful terminal environment never
        # asks for the next command, so no retry is committed for an already-finished course.
        if self._schedule:
            self.pending=True
            self._schedule=False
        return command

    __call__=act

    @property
    def last_action(self):
        return self.base.last_action


def checked_horizon(task,horizon):
    if task not in TASKS:
        raise ValueError("Only the right-arm Lift and Stack grasp have a configured monitor")
    horizon=HORIZONS[task] if horizon is None else horizon
    if type(horizon) is not int or not 1<=horizon<=HORIZONS[task]:
        raise ValueError("Invalid retry horizon for the course")
    return horizon


def attach_monitor(base,*,root,task,path=None,sha256=None,horizon=None,mode=None):
    """Attach a grasp check to an instantiated metric policy; no arguments retain the base."""
    if mode is None and path is None:
        if sha256 is not None:
            raise ValueError("A pinned monitor needs a path or an explicit monitor mode")
        return base
    horizon=checked_horizon(task,horizon)
    if isinstance(base,RetryPolicy):
        if (mode=="visual_lift" and path is None and base.task==task and base.horizon==horizon
                and base.evidence is not None and (sha256 or visual_lift.fingerprint())==base.monitor_sha256):
            return base
        raise ValueError("A grasp monitor is already attached to this policy")
    source=getattr(base,"prefix",base)
    sensor=source.sensor
    if sensor.task!=task:
        raise ValueError("Grasp monitor and frozen perception task differ")
    if mode=="visual_lift":
        if path is not None:
            raise ValueError("visual_lift uses the frozen policy sensor and its pinned rule")
        return RetryPolicy(base,sensor,None,dict(task=task,enabled=True),horizon,evidence=visual_lift.evidence_for(sha256))
    if mode not in (None,"learned") or path is None:
        raise ValueError("Use mode='visual_lift' or provide a trained missed-grasp monitor")
    path=Path(root)/path
    actual=digest(path)
    if sha256 is not None and actual!=sha256:
        raise ValueError("Grasp-monitor checkpoint differs from its pinned artifact")
    monitor,receipt=model.load(path,task=task,device=sensor.device,vision_sha256=sensor.bundle_sha256)
    if receipt["vision_checkpoint_sha256"]!=sensor.checkpoint_sha256:
        raise ValueError("Grasp monitor and frozen vision checkpoint differ")
    return RetryPolicy(base,sensor,monitor,dict(receipt,monitor_sha256=actual),horizon)


def make_manifest(root,task,base,monitor,output,horizon=None,mode=None):
    from embodied_project.strategies.metric_contact import policy as coarse
    from embodied_project.strategies.metric_stack import policy as fine
    root=Path(root).resolve()
    base,output=((root/path).resolve() for path in (base,output))
    if task not in TASKS or output.exists():
        raise ValueError("Use a fresh retry manifest for Lift or Stack")
    kind=torch.load(base,map_location="cpu",weights_only=True).get("format")
    if kind==COARSE:
        _,meta=coarse.load_actor(base,task=task)
        bundle=coarse.detector_path(root,meta)
        deps=dict(planner_sha256=meta["planner_sha256"])
        if digest(root/f"configs/policies/{task}.json")!=deps["planner_sha256"]:
            raise ValueError("Base actor coarse planner differs")
    elif kind==FINE and task=="stack":
        _,meta=fine.load_actor(base,task=task)
        bundle=fine.source_path(root,meta,"vision")
        prefix=fine.source_path(root,meta,"prefix")
        fine.source_path(root,meta,"alignment")
        _,pre=coarse.load_actor(prefix,task=task,vision_sha256=meta["vision_sha256"])
        deps=dict(prefix_sha256=meta["prefix_sha256"],alignment_sha256=meta.get("alignment_sha256"),planner_sha256=pre["planner_sha256"])
        if digest(root/"configs/policies/stack.json")!=deps["planner_sha256"]:
            raise ValueError("Precision rollout prefix's coarse planner differs")
    else:
        raise ValueError("Expected a frozen metric_contact actor or the metric_stack placement actor")
    horizon=checked_horizon(task,horizon)
    if mode=="visual_lift" and monitor is None:
        check=dict(monitor_mode=mode,monitor=None,monitor_sha256=visual_lift.fingerprint(),
                   visual_rule=visual_lift.contract(),monitor_enabled=True,monitor_threshold=None)
    elif mode in (None,"learned") and monitor is not None:
        monitor=(root/monitor).resolve()
        _,record=model.load(monitor,task=task,vision_sha256=digest(bundle))
        check=dict(monitor_mode="learned",monitor=ref(root,monitor),monitor_sha256=digest(monitor),
                   monitor_enabled=record["enabled"],monitor_threshold=record["threshold"])
    else:
        raise ValueError("Supply a learned --monitor or select --mode visual_lift")
    payload=dict(format=FORMAT,task=task,base_format=kind,base=ref(root,base),base_sha256=digest(base),
                 vision=ref(root,bundle),vision_sha256=digest(bundle),max_retries=1,horizon=horizon,**check,**deps)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,payload)
    return output


def read_manifest(root,path,task):
    root=Path(root).resolve()
    item=json.loads((root/path).read_bytes())
    if (item.get("format")!=FORMAT or task!=item.get("task") or task not in TASKS or item.get("max_retries")!=1
            or not 1<=item.get("horizon",0)<=HORIZONS[task]):
        raise ValueError("Incompatible one-retry deployment manifest")
    mode=item.get("monitor_mode","learned")
    if mode=="visual_lift":
        legacy=item.get("monitor_sha256")==visual_lift.fingerprint(legacy=True)
        if (item.get("monitor") is not None or item.get("visual_rule")!=visual_lift.contract(legacy=legacy)
                or item.get("monitor_sha256")!=visual_lift.fingerprint(legacy=legacy)):
            raise ValueError("The pinned early-lift decision rule differs")
        dependencies=("base","vision")
    elif mode=="learned":
        dependencies=("base","vision","monitor")
    else:
        raise ValueError("Unknown monitored-grasp recipe")
    for name in dependencies:
        if digest(root/item[name])!=item[name+"_sha256"]:
            raise ValueError(f"Retry dependency {name} differs from the pinned artifact")
    if digest(root/f"configs/policies/{task}.json")!=item["planner_sha256"]:
        raise ValueError("Retry base planner has changed")
    return item


def load_policy(root,path,*,task,device="cpu"):
    from embodied_project.strategies.metric_contact import policy as coarse
    from embodied_project.strategies.metric_stack import policy as fine
    root=Path(root).resolve()
    meta=read_manifest(root,path,task)
    device=select_device(str(device))
    # This manifest pins the monitor directly, including for older verify_grasp actors.
    # Load their other saved stage controls once and attach the manifest's rule below.
    raw=torch.load(root/meta["base"],map_location="cpu",weights_only=True)
    base_feedback=dict(raw.get("feedback") or {})
    base_feedback.pop("verify_grasp",None)
    del raw
    if meta["base_format"]==COARSE:
        base=coarse.load_policy(root,meta["base"],task=task,device=str(device),vision=meta["vision"],feedback=base_feedback)
        sensor=base.sensor
    elif meta["base_format"]==FINE and task=="stack":
        base=fine.load_policy(root,meta["base"],task=task,device=str(device),feedback=base_feedback)
        sensor=base.prefix.sensor
    else:
        raise ValueError("Unsupported frozen monitored actor")
    policy=attach_monitor(base,root=root,task=task,path=meta["monitor"],sha256=meta["monitor_sha256"],
                          horizon=meta["horizon"],mode=meta.get("monitor_mode","learned"))
    if (meta["vision_sha256"]!=sensor.bundle_sha256 or policy.enabled!=meta["monitor_enabled"]
            or policy.threshold!=meta["monitor_threshold"]):
        raise ValueError("Retry monitor, RGB model and published decision threshold differ")
    return policy


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--base","--actor",type=Path,required=True)
    p.add_argument("--monitor",type=Path)
    p.add_argument("--mode",choices=("learned","visual_lift"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--horizon",type=int)
    a=p.parse_args(argv)
    print(make_manifest(a.root,a.task,a.base,a.monitor,a.output,a.horizon,a.mode),flush=True)


if __name__=="__main__":
    main()
