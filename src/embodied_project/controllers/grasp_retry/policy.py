"""Confirm the grasp with the wrist camera and retry within the physical time budget."""


from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.observations import camera_observation
import embodied_project.controllers.grasp_retry.evidence as visual_lift
from embodied_project.controllers.grasp_retry import TASKS


HORIZONS = {"lift":200,"stack":400}


def reserve_steps(planner,task,precision):
    if task=="lift":
        return sum(m.steps for m in planner.motions)+5
    phases=planner.demo.phases
    if precision:
        import embodied_project.policy.stack.policy as fine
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
        return phase[2] if self.evidence.samples(phase[2],phase[3]) else None

    @property
    def required_cameras(self):
        names=self.base.required_cameras
        if self.pending:
            # The retry will ask the original RGB planner for a fresh scene at this same tick.
            return tuple(dict.fromkeys((*names,"front")))
        if self.monitor_tick() is not None:
            return tuple(dict.fromkeys((*names,"front","right_wrist")))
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
        positive, row = self.evidence.observe(self.sensor, obs, tick, ARM_INDEX["right"])
        self.events["visual_checks"].append(row)
        if positive or tick == self.planner.motion_phase[3] - 1:
            self.finished_check = True
            self.schedule_retry(tick, positive)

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
    raise ValueError("Expected the published visual lift monitor")
