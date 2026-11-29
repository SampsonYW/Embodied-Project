"""Task-space pick and place using RGB localization and measured joint feedback."""
from dataclasses import dataclass

import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.perception.estimators import PoseEstimator, PoseUnavailable
from embodied_project.rig import CUBE_HALF_SIZE_M, LEFT_CELL, LIFT_CELL
from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
from .geometry import BASES, cell_center, kinematics, reachable_hover
from .acquisition import SETTLE_TICKS, TargetAcquisition, clear_of_shared_area
from .prior import StackPolicy


# Effective pad contact points in gripper_link coordinates for open and loaded grasps.
TOOLS = {"lift": ((0.044, 0., -0.103), (0.011, 0., -0.108)),
         "sort": ((0.025, 0., -0.100), (0.017, 0., -0.100))}
PICK_TICKS = (24, 22, 20, 26)
SORT_RETRY_PICK_TICKS = (4, 12, 12, 13)
SORT_PLACE_TICKS = (28, 25, 16, 18)
SORT_REOPEN_TICKS, SORT_HOME_TICKS, SORT_SETTLE_TICKS = 6, 21, 8
# The SO-101 pad separation is 59 mm at approach and 30 mm at first cube contact.
SORT_RETRY_APPROACH_RAD, SORT_CUBE_WIDTH_RAD = .55, .16


def make_policy(task, residual, estimator: PoseEstimator):
    if task == "stack":
        return StackPolicy(residual, estimator)
    return PickPlacePolicy(task, residual, estimator)


@dataclass(frozen=True)
class Motion:
    xyz: np.ndarray | None
    opening: float
    steps: int
    home: bool = False


@dataclass
class SortMissMotion:
    arm: str
    outcome: str
    hover: np.ndarray
    tick: int = 0
    start: np.ndarray | None = None


class PickPlacePolicy:
    """Each leg requests a new object pose before moving an arm toward it."""
    def __init__(self, task, residual, estimator):
        if task not in TOOLS:
            raise ValueError(f"Unsupported tabletop task {task}")
        self.task = task
        self.residual = residual
        self.estimator = estimator
        self.fast_handoff = False
        self.adapt_hover = False
        self.guarded_stages = False
        self.reset()

    def reset(self):
        self.leg = self.phase = self.tick = 0
        self.motions = []
        self.finished = False
        self.command = None
        self.home = self.close_jaw = self.grasp_target_xy = None
        self.acquisition = TargetAcquisition()
        self.settle_ticks = 0
        self.skipped_reason = None
        self.diagnostics = {}
        self._right_home = None
        self._wait_for_home = False
        self._last_hover = {}
        self._open_pick_hover = {}
        self._short_pick = None
        self._retry_quarter_turn = 0
        self._retry_neighbor = None
        self._miss_motion = None
        self._clock = 0
        self.sort_recovery_command = False
        self.sort_grasp_attempts = {"right": 0, "left": 0}

    @property
    def needs_image(self):
        return not self.finished and not self.motions and not self._wait_for_home and self._miss_motion is None

    @property
    def motion_phase(self):
        if self._miss_motion is not None:
            rec = self._miss_motion
            if rec.tick < SORT_REOPEN_TICKS:
                return rec.arm, 9, rec.tick, SORT_REOPEN_TICKS
            return rec.arm, 8, rec.tick - SORT_REOPEN_TICKS, SORT_HOME_TICKS
        if self.finished or not self.motions:
            return None
        return self.arm, self.phase, self.tick, self.motions[self.phase].steps

    def retry_grasp(self, arm):
        self.close_jaw = self.grasp_target_xy = None
        self.acquisition.finish("new_attempt")
        self._miss_motion = self._short_pick = None
        if arm == "right":
            self._right_home = None
        # A retried left grasp gets a fresh frame after any unfinished right-arm parking.
        self._wait_for_home = self._right_home is not None
        self.leg = int(arm == "left")
        self.phase = self.tick = 0
        self.motions = []
        self.finished = False

    @property
    def required_cameras(self):
        return self.estimator.cameras if self.needs_image and not self.acquisition.clearing_for_ik else ()

    def handle_grasp_miss(self, arm, remaining_steps=None):
        """Apply an external visual miss verdict before the active Sort lift's next command."""
        phase = self.motion_phase
        if self.task != "sort" or phase is None or phase[:2] != (arm, 3):
            return "ignored"
        if remaining_steps is not None and (not isinstance(remaining_steps, (int, np.integer)) or remaining_steps < 0):
            raise ValueError("remaining_steps must include this tick and be nonnegative")
        remaining = max(0, 400 - self._clock)
        if remaining_steps is not None:
            remaining = min(remaining, int(remaining_steps))
        final_release = sum(SORT_PLACE_TICKS[:3]) + SORT_SETTLE_TICKS
        other_leg = sum(PICK_TICKS) + final_release
        required = SORT_REOPEN_TICKS + sum(SORT_RETRY_PICK_TICKS)
        if arm == "right":
            # Reserve the full right-arm retreat. Fast handoff parks the right arm while
            # the left approaches; its normal clearance and camera gates remain in force.
            required += sum(SORT_PLACE_TICKS) + (0 if self.fast_handoff else SORT_HOME_TICKS) + other_leg
        else:
            required += final_release
        can_retry = self.sort_grasp_attempts[arm] == 0 and remaining >= required
        can_switch = arm == "right" and remaining >= SORT_REOPEN_TICKS + SORT_HOME_TICKS + other_leg
        if can_retry:
            outcome = "retry"
        elif can_switch:
            outcome = "skip_arm"
        else:
            outcome = "finish"
        self.diagnostics.setdefault("sort_grasp_misses", []).append(dict(arm=arm, step=self._clock + 1,
            lift_tick=phase[2], attempt=self.sort_grasp_attempts[arm], remaining_steps=remaining,
            required_retry_steps=required, outcome=outcome))
        if can_retry:
            self.sort_grasp_attempts[arm] += 1
        self._begin_sort_clear(arm, outcome)
        return outcome

    def _begin_sort_clear(self, arm, outcome):
        # Recover above the old pick before asking the front camera where the cube is now.
        self._miss_motion = SortMissMotion(arm, outcome, self._open_pick_hover[arm].copy())
        self.motions = []
        self.phase = self.tick = 0
        self._short_pick = None
        self._retry_quarter_turn = 0
        self._retry_neighbor = None

    def _sort_clear_command(self, measured):
        self.sort_recovery_command = True
        rec = self._miss_motion
        row = ARM_INDEX[rec.arm]
        parking = rec.tick >= SORT_REOPEN_TICKS
        tick = rec.tick - SORT_REOPEN_TICKS if parking else rec.tick
        length = SORT_HOME_TICKS if parking else SORT_REOPEN_TICKS
        if tick == 0:
            rec.start = self.command[row].copy() if parking else measured[row].copy()
        target = np.array([0., 0., 0., 0., 0., 1.]) if parking else rec.hover
        fraction = min(1., (tick + 1)/(.76 * length))
        self.command[row] = np.clip(rec.start + fraction * (target - rec.start), *kinematics(rec.arm).limits)
        rec.tick += 1
        if tick + 1 == length and (parking or rec.outcome != "skip_arm"):
            self._miss_motion = None
            if rec.outcome == "retry":
                self._short_pick = rec.arm
            elif rec.outcome == "skip_arm":
                if self.guarded_stages and not clear_of_shared_area("right", measured[row]):
                    self.finished = True
                    self.diagnostics["control_failure"] = "right_arm_not_clear"
                else:
                    self.leg = 1
                    self.skipped_reason = "right_grasp_unconfirmed"
            else:
                self.finished = True
                if self.guarded_stages:
                    self.diagnostics["control_failure"] = "grasp_unconfirmed"
        return self.command.copy()

    def _pick_poses(self, observation, color, short_pick):
        estimate = self.estimator.estimate
        if short_pick and self.arm == "right" and hasattr(kinematics("right"), "grasp_face"):
            try:
                return estimate(observation, ("red", "green"), self.diagnostics)
            except (ValueError, KeyError):
                pass  # Neighbor visibility is optional when replanning a right pickup.
        return estimate(observation, (color,), self.diagnostics)

    def _plan(self, observation):
        self.arm = "left" if self.leg else "right"
        color = "green" if self.leg else "red"
        short_pick = self._short_pick == self.arm
        def estimate():
            return self._pick_poses(observation, color, short_pick)
        poses = self.acquisition.observe(estimate, (color,)) if self.guarded_stages else estimate()
        pose, other = poses[color], poses.get("green") if short_pick and self.arm == "right" else None
        source, self.heading = pose.xy_m, pose.yaw_rad
        self.grasp_target_xy = np.asarray(source).copy()
        base = BASES[self.arm]
        pick = np.r_[source, CUBE_HALF_SIZE_M] + self.residual.offset(source, base, placing=False)
        up = np.array([0., 0., 0.074])
        approach, lower, close, lift = SORT_RETRY_PICK_TICKS if short_pick else PICK_TICKS
        opening = SORT_RETRY_APPROACH_RAD if short_pick else 1.
        if short_pick:
            # Aim between the two pads on the upper half of the block. Centering the
            # moving jaw's sweep keeps the fixed finger from pushing the target away.
            pick = pick + np.array([0., 0., CUBE_HALF_SIZE_M / 3])
        self.motions = [Motion(pick + up, opening, approach), Motion(pick, opening, lower),
                        Motion(pick if short_pick else None, 0.09, close),
                        Motion(pick + up, 0.09, lift)]
        self._retry_quarter_turn = 0
        if other is not None:
            from .sort_retry_axis import select_axis
            measured = observation["joint_position"][ARM_INDEX[self.arm]]
            self._retry_neighbor = np.asarray(other.xy_m, dtype=float)
            self._retry_quarter_turn, report = select_axis(kinematics(self.arm), measured, self.motions,
                self.heading, self._retry_neighbor, SORT_CUBE_WIDTH_RAD, self.adapt_hover)
            self.diagnostics["sort_retry_axis"] = report
        if self.task == "lift":
            return
        dest = cell_center(LEFT_CELL if self.arm == "left" else LIFT_CELL)
        height = CUBE_HALF_SIZE_M + 0.004
        place = np.r_[dest, height] + self.residual.offset(dest, base, placing=True)
        transfer, lower, release, retreat = SORT_PLACE_TICKS
        self.motions.extend([Motion(place + up * 0.8, 0.09, transfer), Motion(place, 0.09, lower),
                             Motion(None, 0.78, release), Motion(place + up * 0.8, 1., retreat)])
        if self.task == "sort" and self.leg == 0:
            self.motions.append(Motion(None, 1., SORT_HOME_TICKS, home=True))

    @staticmethod
    def _fraction(tick, move):
        return min(1., tick / (0.76 * move.steps))

    def _overlap_right_home(self, measured):
        """At the end of the right retreat, verify opening, height and the outboard parking path."""
        q = np.asarray(measured[ARM_INDEX["right"]])
        home = self.motions[-1]
        self.diagnostics.update(sort_handoff="serial_clearance", sort_handoff_saved_steps=0)
        if not np.isfinite(q).all() or q[-1] < self.motions[-3].opening:
            return False
        fk, tool = kinematics("right"), TOOLS["sort"][0]
        pose = fk.gripper(q)
        point = pose[:3, 3] + pose[:3, :3] @ tool
        if not (LIFT_CELL[0] <= point[0] <= LIFT_CELL[1] and LIFT_CELL[2] <= point[1] <= LIFT_CELL[3]
                and point[2] >= 4 * CUBE_HALF_SIZE_M):
            return False
        start = self.command[ARM_INDEX["right"]].copy()
        target = np.array([0., 0., 0., 0., 0., home.opening])
        for tick in range(1, home.steps + 1):
            pose = fk.gripper(start + self._fraction(tick, home) * (target - start))
            pad_y = pose[1, 3] + pose[1, :3] @ tool
            if max(pose[1, 3], pad_y) > LIFT_CELL[3]:
                return False
        self._right_home = (home, start, target)
        self._home_tick = 0
        return True

    def _advance_right_home(self):
        home, start, target = self._right_home
        self._home_tick += 1
        # Only the right row belongs to the overlapping return.
        self.command[ARM_INDEX["right"]] = start + self._fraction(self._home_tick, home) * (target - start)
        if self._home_tick == home.steps:
            self._right_home = None
            self._wait_for_home = False

    def _solve_sort_transit(self, model, xyz, move, tool):
        """A contact-loaded joint posture can seed a different branch of the same bounded IK."""
        def solve(seed):
            return self._grasp(model, xyz, move, seed, tool)

        try:
            return solve(self.start)
        except ValueError as original:
            for name, seed in (("previous_hover", self._last_hover.get(self.arm)), ("neutral", np.zeros(6))):
                if seed is None or np.array_equal(seed, self.start):
                    continue
                try:
                    target = solve(seed)
                except ValueError:
                    continue
                # A seed is never a commanded pose. Screen the actual joint interpolation
                # for a dip below the lower endpoint before adopting another IK solution.
                start_pose = model.gripper(self.start)
                floor = min(start_pose[2, 3] + start_pose[2, :3] @ tool, xyz[2]) - .0004
                for tick in range(1, move.steps + 1):
                    q = self.start + self._fraction(tick, move) * (target - self.start)
                    pose = model.gripper(q)
                    if pose[2, 3] + pose[2, :3] @ tool < floor:
                        break
                else:
                    self.diagnostics.setdefault("transit_ik_reseeds", []).append(dict(
                        arm=self.arm, phase=self.phase, seed=name, target_m=np.asarray(xyz).tolist()))
                    return target
            raise original

    def _grasp(self, model, xyz, move, seed, tool):
        if self._short_pick == self.arm and self.phase <= 3 and self._retry_quarter_turn:
            return model.grasp_face(xyz, self.heading, move.opening, seed, tool, quarter_turn=self._retry_quarter_turn)
        return model.grasp(xyz, self.heading, move.opening, seed, tool)

    def __call__(self, observation):
        self._clock += 1
        self.sort_recovery_command = False
        measured = observation["joint_position"]
        if self.command is None:
            self.command = np.array(measured, copy=True)
            self.home = self.command.copy()
        if self.finished:
            if self.guarded_stages and "control_failure" not in self.diagnostics:
                self.settle_ticks += 1
                if self.settle_ticks >= SETTLE_TICKS:
                    self.diagnostics["control_failure"] = self.skipped_reason or "motion_complete_without_success"
            return self.command.copy()
        if self._miss_motion is not None:
            return self._sort_clear_command(measured)
        if self._wait_for_home:
            self._advance_right_home()
            return self.command.copy()
        acquiring = self.needs_image
        early_view = self._right_home is not None and acquiring
        solving_approach = False
        try:
            if acquiring:
                if self.guarded_stages and self.acquisition.clearing_for_ik:
                    raise PoseUnavailable("Retracting before a fresh IK solve")
                self._plan(observation)
                if early_view and self.diagnostics.get("green_heading_fallback", False):
                    raise ValueError("Green silhouette unclear before right arm is parked")
                solving_approach = True
            move = self.motions[self.phase]
            row = ARM_INDEX[self.arm]
            if self.tick == 0:
                self.start = np.asarray(measured[row]).copy()
                if move.home:
                    self.target = np.array([0., 0., 0., 0., 0., move.opening])
                elif move.xyz is None:
                    self.target = self.command[row].copy()
                    self.target[-1] = move.opening
                else:
                    model = kinematics(self.arm)
                    tool = TOOLS[self.task][int(move.opening < 0.4)]
                    if self._short_pick == self.arm and self.phase <= 3:
                        jaw = self.start[5] if self.phase == 3 else move.opening
                        tool = pad_midpoint_in_gripper(max(jaw, SORT_CUBE_WIDTH_RAD))
                    def solve(xyz):
                        if self.adapt_hover and self.task == "sort" and self.phase in (3, 4, 7):
                            return self._solve_sort_transit(model, xyz, move, tool)
                        return self._grasp(model, xyz, move, self.start, tool)
                    if self.adapt_hover and self.phase in (0, 3):
                        self.target = reachable_hover(solve, move.xyz, self.diagnostics, self.arm, self.phase)
                    else:
                        self.target = solve(move.xyz)
                    if self._short_pick == self.arm and self._retry_quarter_turn and self.phase == 1:
                        from .sort_retry_axis import clear_descent
                        if not clear_descent(model, self.start, self.target, self._retry_neighbor):
                            raise ValueError("Measured retry wrist cannot descend clear of the neighboring block")
                    if self.task == "sort" and self.phase == 0:
                        self._open_pick_hover[self.arm] = self.target.copy()
                        self._open_pick_hover[self.arm][-1] = 1.
                    if self.adapt_hover and self.task == "sort" and self.phase in (0, 3, 4):
                        self._last_hover[self.arm] = self.target.copy()
                if self.guarded_stages:
                    if self.phase == 0:
                        self.acquisition.finish("recovered")
                        self.close_jaw = None
                    if self.phase == 3 and self.close_jaw is not None:
                        self.start[5] = self.close_jaw
            self.tick += 1
            if self._short_pick == self.arm and self._retry_quarter_turn and self.phase == 0:
                fraction = self.tick / move.steps
            else:
                fraction = self._fraction(self.tick, move)
            self.command[row] = self.start + fraction * (self.target - self.start)
            if self._right_home is not None:
                if early_view:
                    self.diagnostics.update(sort_handoff="parallel_home",
                                            sort_handoff_saved_steps=self._right_home[0].steps - self._home_tick)
                self._advance_right_home()
            if self.tick == move.steps:
                self.tick = 0
                self.phase += 1
                if (self.fast_handoff and self.task == "sort" and self.arm == "right"
                        and self.phase == len(self.motions) - 1 and self.motions[-1].home
                        and self._overlap_right_home(measured)):
                    self.phase += 1
                if self.phase == len(self.motions):
                    self.motions = []
                    self.phase = 0
                    self._short_pick = None
                    self.leg += 1
                    self.finished = self.leg >= (2 if self.task == "sort" else 1)
        except ValueError as exc:
            if self.guarded_stages and acquiring and not early_view and (isinstance(exc, PoseUnavailable) or solving_approach):
                self.motions = []
                row = ARM_INDEX[self.arm]
                unavailable = isinstance(exc, PoseUnavailable)
                exhausted = self.acquisition.recover(self.command, measured, row, self.home, self.diagnostics,
                    self.arm, exc, unreachable=not unavailable)
                if exhausted:
                    other_arm = self.task == "sort" and self.arm == "right"
                    skip = other_arm and clear_of_shared_area(self.arm, measured[row])
                    self.acquisition.finish("skip_arm" if skip else "end_episode")
                    self._short_pick = self.close_jaw = None
                    if skip:
                        self.leg = 1
                        self.skipped_reason = "right_target_unavailable" if unavailable else "right_target_unreachable"
                    else:
                        self.finished = True
                        self.diagnostics["control_failure"] = ("right_arm_not_clear" if other_arm else
                            "target_unavailable" if unavailable else "target_unreachable")
                return self.command.copy()
            if self._short_pick == self.arm and self.phase <= 3 and not early_view:
                outcome = "skip_arm" if self.arm == "right" else "finish"
                self.diagnostics.setdefault("sort_retry_rejections", []).append(dict(
                    arm=self.arm, step=self._clock, phase=self.phase, reason=str(exc), outcome=outcome))
                self._begin_sort_clear(self.arm, outcome)
                return self._sort_clear_command(measured)
            if early_view:
                self.diagnostics.update(sort_handoff="serial_reobserve", sort_handoff_reason=str(exc),
                                        sort_handoff_saved_steps=0)
                self.motions = []
                self._wait_for_home = True
                self._advance_right_home()
                return self.command.copy()
            self.diagnostics["rejection"] = str(exc)
            if self.motion_phase:
                self.diagnostics["rejection_phase"] = dict(arm=self.arm, phase=self.phase, tick=self.tick)
            self.finished = True
            if self.guarded_stages:
                self.diagnostics["control_failure"] = "invalid_observation" if acquiring and not solving_approach else "waypoint_unreachable"
        return self.command.copy()
