"""Training-only privileged expert and physical qualification of its executed commands."""

from collections import Counter
import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.training.imitation.attachment import carried_arms
from embodied_project.training.imitation.cartesian_teacher import CartesianTeacher, translated_command
from embodied_project.training.imitation.contact_truth import HANDOFF_FRAMES, HANDOFF_M, trial
from embodied_project.training.imitation.features import CachedNominal
from embodied_project.training.rollout import MotionClock
from embodied_project.controllers.tabletop.geometry import cell_center, kinematics
import embodied_project.policy.contact.policy as policy


METHOD = "pad_midpoint_and_loaded_placement_two_pad_handoff_v2"
LEGACY_METHOD = "pad_midpoint_and_loaded_placement_v1"
PHASES = {"lift": (1, 2), "stack": (1, 2, 5, 6), "sort": (1, 2, 5, 6)}
# The two effective landmarks specified in LiftEnv._load_task_assets apply to both SO-101s.
PAD_POINTS = {"gripper_link": np.array([-.009489, .003824, -.100844, 1.]),
              "moving_jaw_so101_v1_link": np.array([-.012036, -.075484, .014193, 1.])}


class PhysicalExpert(CartesianTeacher):
    def __init__(self, source, task):
        super().__init__(source, task, teach_pick=True, teach_place=task != "lift")
        self.two_pad_streak = Counter()
        self.certified = set()
        self.placement_delta = {}
        self.pick_delta = {}

    def reset_arm(self, arm):
        """A new physical grasp needs a fresh attachment, target and contact history."""
        self.picked.discard(arm)
        self.certified.discard(arm)
        for history in (self.two_pad_streak, self.pick_shift, self.pick_delta, self.held_offset,
                        self.place_shift, self.placement_delta, self.last_place_command):
            history.pop(arm, None)
        discard_arm_rows(self.records, 0, arm)
        self.captured = None

    def bind(self, sim):
        super().bind(sim)
        self.pads = {arm: {link.name: link for link in links} for arm, links in self.fingers.items()}

    def geometry(self, arm):
        pose = {name: link.entity_pose.to_transformation_matrix() for name, link in self.pads[arm].items()}
        fixed = pose["gripper_link"]
        pads = [(pose[name] @ point)[:3] for name, point in PAD_POINTS.items()]
        mid = np.mean(pads, axis=0)
        return mid, fixed[:3, :3].T @ (mid - fixed[:3, 3])

    def __call__(self, obs):
        phase = self.actor.phase
        previous = self.last_place_command.get(phase[0]) if phase else None
        command = super().__call__(obs)
        if self.captured is None:
            return command
        arm, stage, _, nominal = self.captured
        _, _, tick, length = phase
        row = ARM_INDEX[arm]
        color = "red" if arm == "right" else "green"
        cube = getattr(self.sim, color + "_cube")
        cube_pose = cube.get_pose().to_transformation_matrix()
        center = cube_pose[:3, 3]
        half = self.sim.task_config.cube_half_size_m
        bottom = center[2] - half * np.abs(cube_pose[2, :3]).sum()
        fingers = self.touching(arm, cube)
        q = np.asarray(obs["joint_position"][row])
        model = kinematics(arm)
        if stage == 3:
            self.two_pad_streak[arm] = self.two_pad_streak[arm]+1 if fingers == 2 and bottom >= HANDOFF_M else 0
            if self.two_pad_streak[arm] >= HANDOFF_FRAMES:
                self.certified.add(arm)
            if fingers == 2:
                held = model.gripper(q)
                self.held_offset[arm] = held[:3, :3].T @ (center - held[:3, 3])
            return command
        if stage in (1, 2):
            midpoint, local = self.geometry(arm)
            planned = model.gripper(nominal)
            planned_mid = planned[:3, 3] + planned[:3, :3] @ local
            # Preserve coarse approach height. Once near the grasp, also correct its pad-centre height.
            displacement = np.r_[center[:2] - planned_mid[:2], 0.]
            if stage == 2 or tick >= .75 * length:
                displacement[2] = np.clip(center[2]-planned_mid[2], -.004, .004)
            if fingers < 2 or arm not in self.pick_delta:
                self.pick_delta[arm] = displacement
            target = translated_command(arm, nominal, local, self.pick_delta[arm])
            if stage == 2:
                error = center - midpoint
                aligned = np.linalg.norm(error[:2]) <= half and abs(error[2]) <= 1.5*half
                if fingers == 2:
                    # Maintain a small closing drive relative to the physically loaded jaw.
                    target[5] = np.clip(q[5]-.035, nominal[5]-.07, nominal[5]+.07)
                elif aligned:
                    target[5] = nominal[5]-.045
                elif tick < .7*length:
                    target[5] = max(nominal[5], q[5])  # leave time for the pads to centre
        elif stage in (5, 6) and arm in self.picked and arm in self.held_offset:
            local = self.held_offset[arm]
            planned = model.gripper(nominal)
            last = model.gripper(previous if previous is not None else nominal)
            increment = planned[:3, 3]-last[:3, 3]+(planned[:3, :3]-last[:3, :3])@local
            if self.task == "stack":
                support = self.sim.green_cube.get_pose().to_transformation_matrix()
                xy = support[:2, 3]
                height = support[2, 3] + half*np.abs(support[2, :3]).sum()
                tolerance = self.sim.task_config.center_tolerance_m
            else:
                xy = cell_center(getattr(self.sim.task_config, color+"_target"))
                height, tolerance = 0., half
            if fingers == 2:
                shift = np.r_[xy-center[:2]-increment[:2], 0.]
                if stage == 6 or tick >= .65*length:
                    shift[2] = np.clip(height + .0005 - bottom - increment[2], -.007, .007)
                self.placement_delta[arm] = shift
            if arm not in self.placement_delta:
                return command
            target = translated_command(arm, nominal, local, self.placement_delta[arm])
            if stage == 5 and fingers == 2:
                target[5] = np.clip(q[5]-.035, nominal[5]-.06, nominal[5]+.06)
            elif stage == 6 and fingers:
                ready = np.linalg.norm(center[:2]-xy) <= tolerance and bottom-height <= .004
                target[5] = nominal[5]+.055 if ready else min(nominal[5], self.planner.start[5])
        else:
            return command
        command[row] = np.clip(target, self.actor.contract.lower, self.actor.contract.upper)
        return command


def discard_arm_rows(rows, arm_column, arm):
    before = len(rows)
    rows[:] = [row for row in rows if row[arm_column] != arm]
    return before - len(rows)


class Rollout:
    def __init__(self, student):
        self.student = student
        self.source = CachedNominal(student, student.task)
        self.expert = PhysicalExpert(self.source, student.task)
        self.rows = []
        self.clock = MotionClock(student.task)
        self.discarded_by_arm = Counter()

    @property
    def discarded(self):
        return sum(self.discarded_by_arm.values())

    @property
    def last_motion_phase(self):
        return self.clock.phase

    @property
    def last_restarted_arms(self):
        return self.clock.restarted

    @property
    def planner(self):
        return self.student.planner

    @property
    def required_cameras(self):
        return self.student.required_cameras

    @property
    def diagnostics(self):
        return self.student.diagnostics

    def __call__(self, observation):
        decision = self.clock.prepare(self.student, observation)
        self.source.phase = self.clock.phase
        for arm in self.clock.restarted:
            self.discarded_by_arm[arm] += discard_arm_rows(self.rows, 0, arm)
            self.expert.reset_arm(arm)
        self.source.command = self.student.last_nominal.copy()
        proposal = self.expert(observation)
        if decision is None:
            issued = self.student.act(observation)
            if not np.array_equal(issued, self.source.command):
                raise RuntimeError("A teacher changed a planner-owned phase")
            return issued
        row = ARM_INDEX[decision.arm]
        nominal = decision.nominal
        wanted = proposal[row]
        issued = self.student.act(observation, action=policy.encode_action(nominal, wanted))
        label = policy.encode_action(nominal, issued[row])
        if not np.allclose(policy.decode_action(nominal, label), issued[row], atol=2e-6, rtol=0):
            raise RuntimeError("The teacher's encoded residual does not replay its issued joint command")
        self.rows.append((decision.arm, decision.phase, decision.window.copy(), label, wanted-nominal,
                          nominal.copy(), issued[row].copy(), decision.measured.copy()))
        if decision.phase in (5, 6):
            self.expert.last_place_command[decision.arm] = issued[row].copy()
        return issued


def demonstrated_episode(student, seed, noise, stop):
    student.reset()
    rollout = Rollout(student)
    task = student.task
    info = trial(task, rollout, seed, noise, stop, on_reset=rollout.expert.bind, handoff_pads=2)
    if info is None:
        raise InterruptedError("Physical teacher collection stopped")
    held = set(carried_arms(task, info)) & rollout.expert.certified
    rows = [(x, y, raw, seed, ARM_INDEX[arm], phase, nominal, issued, measured)
            for arm, phase, x, y, raw, nominal, issued, measured in rollout.rows
            if arm in held and (info["success"] or (task != "lift" and phase in (1, 2)))]
    counts = Counter(f"{arm}:{stage}" for arm, stage, *_ in rollout.rows
                     if arm in held and (info["success"] or (task != "lift" and stage in (1, 2))))
    info.update(verified_arms=sorted(held), qualified_ticks=len(rows), qualified_ticks_by_arm_phase=dict(counts),
                discarded_pre_retry_ticks=rollout.discarded, discarded_pre_retry_ticks_by_arm=dict(rollout.discarded_by_arm),
                retries_by_arm=dict(rollout.clock.retries))
    return info, rows
