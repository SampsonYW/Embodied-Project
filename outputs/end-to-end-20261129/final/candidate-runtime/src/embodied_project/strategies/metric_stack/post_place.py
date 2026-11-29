"""Inspect a released Stack and reseat its upper cube once using live RGB and joint encoders."""

from collections import deque

import numpy as np

from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.strategies.hybrid.sim_teacher import translated_command
from embodied_project.strategies.metric_contact.gripper_geometry import attachment_in_gripper, pad_midpoint_in_gripper
from embodied_project.strategies.tabletop.geometry import kinematics


SIDE = 2 * CUBE_HALF_SIZE_M
TOLERANCE = .006
SETTLE = 12
HORIZON = 400
HOLD_JAW = .19
DURATIONS = dict(clear=6, above=8, lower=9, close=16, lift=12, center=10, seat=8, open=12, withdraw=8, check=6)


def world_point(q, local):
    tf = kinematics("right").gripper(q)
    return tf[:3, 3] + tf[:3, :3] @ local


def pad(q, jaw=None):
    return world_point(q, pad_midpoint_in_gripper(q[5] if jaw is None else jaw))


def reading(sense, q):
    if sense.source != "two_wrists" or min(sense.red_visible_prob, sense.green_visible_prob) < .80:
        return None
    world, front = {}, {}
    for color in ("red", "green"):
        xy, relative, _ = sense.metrics[color]
        world[color] = world_point(q, attachment_in_gripper(relative, q[5]))
        front[color] = np.asarray(xy, dtype=float)
    wrist_delta = world["red"] - world["green"]
    front_delta = front["red"] - front["green"]
    if not np.isfinite(np.r_[wrist_delta, front_delta]).all():
        return None
    xy = .5 * (front_delta + wrist_delta[:2])
    green = np.r_[.5 * (front["green"] + world["green"][:2]), world["green"][2]]
    return dict(xy=xy, wrist=wrist_delta[:2], front=front_delta, green=green, red=world["red"],
                gap=float(wrist_delta[2] - SIDE))


class PostPlacement:
    def __init__(self):
        self.phase, self.tick = "settle", 0
        self.recent = deque(maxlen=3)
        self.clear_views = 0
        self.report = dict(attempted=False, phase="settle", observations=0)

    @property
    def wants_frame(self):
        return ((self.phase == "settle" and self.tick >= SETTLE-4 and self.tick % 2 == 0)
                or (self.phase == "lift" and self.tick >= DURATIONS["lift"]-4)
                or (self.phase == "center" and self.tick >= 6 and self.tick % 2 == 0)
                or (self.phase == "check" and self.tick % 2 == 0))

    def finish(self, reason):
        self.phase = "done"
        self.report.update(phase="done", result=reason)

    def observe(self, sense, measured):
        view = reading(sense, measured)
        self.report["observations"] += 1
        if self.phase in ("settle", "check"):
            self.recent.append(view)
        elif self.phase == "lift":
            valid = (view is not None and measured[5]-HOLD_JAW > .008 and
                     view["red"][2] - self.red_z > .005 and view["gap"] - self.gap > .005 and
                     abs(view["green"][2] - self.green_z) < .007 and
                     np.linalg.norm(view["green"][:2] - self.green[:2]) < .008)
            self.clear_views = self.clear_views + 1 if valid else 0
            if view is not None:
                self.report["lift_check"] = dict(red_rise_m=float(view["red"][2]-self.red_z),
                    separation_rise_m=float(view["gap"]-self.gap),
                    green_motion_m=float(np.linalg.norm(view["green"]-self.green)), jaw_rad=float(measured[5]))
            if valid:
                # Both objects are in the same wrist image. This signed 3D difference
                # remains in metric coordinates as the top cube changes height.
                self.lift_xy = view["wrist"]
                self.report["lifted_xy_m"] = self.lift_xy.tolist()
            self.report["verified_lift_frames"] = self.clear_views
        elif self.phase == "center" and view is not None:
            if (view["gap"] > self.gap + .004 and abs(view["green"][2]-self.green_z) < .007
                    and np.linalg.norm(view["front"]-view["wrist"]) < .012):
                error = view["wrist"]
                self.report["centering_xy_m"] = error.tolist()
                if np.linalg.norm(error) > .003:
                    self.shift -= error * min(.5, .0015 / np.linalg.norm(error))
                    self.shift *= min(1., .020 / max(np.linalg.norm(self.shift), 1e-8))
                    self.report["translation_m"] = self.shift.tolist()

    def assess(self, measured, clock):
        if len(self.recent) < 3 or any(v is None for v in self.recent) or measured[5] < .55:
            self.finish("no_clear_released_view")
            return
        views = tuple(self.recent)
        xy = np.median([v["xy"] for v in views], axis=0)
        self.report["released_xy_m"] = xy.tolist()
        if any(abs(v["gap"]) > .009 or abs(v["green"][2] - CUBE_HALF_SIZE_M) > .009
               or np.linalg.norm(v["front"] - v["wrist"]) > .006
               or np.linalg.norm(v["xy"] - xy) > .002 for v in views):
            self.finish("unstable_or_uncertain_support")
            return
        if any(min(np.linalg.norm(v["front"]), np.linalg.norm(v["wrist"])) <= TOLERANCE
               or np.linalg.norm(v["xy"]) > CUBE_HALF_SIZE_M for v in views):
            self.finish("no_confirmed_supported_offset")
            return
        if HORIZON - clock < sum(DURATIONS.values()):
            self.finish("insufficient_time")
            return
        self.xy = xy
        self.green = np.median([v["green"] for v in views], axis=0)
        self.green_z = self.green[2]
        self.gap = float(np.median([v["gap"] for v in views]))
        self.red_z = float(np.median([v["red"][2] for v in views]))
        # The top cube is supported. Center the open pads on its upper half so the
        # fingers stay above the lower cube throughout the new grasp.
        self.touch = self.green + np.r_[xy, SIDE+.008]
        self.start = pad(measured)
        self.shift = np.zeros(2)
        self.initial_jaw = float(measured[5])
        self.begin("clear")
        self.report.update(attempted=True, first_recovery_step=clock+1)

    def begin(self, phase):
        self.phase, self.tick = phase, 0
        self.report["phase"] = phase

    def move(self, command, target, jaw, effective_jaw=None):
        local = pad_midpoint_in_gripper(jaw if effective_jaw is None else effective_jaw)
        error = target - world_point(command, local)
        error *= min(1., .0025 / max(np.linalg.norm(error), 1e-8))
        updated = translated_command("right", command, local, error)
        updated[5] = jaw
        return updated

    def act(self, command, measured, clock):
        if self.phase == "settle":
            if self.tick < SETTLE:
                self.tick += 1
                return command
            self.assess(measured, clock)
        if self.phase == "done":
            return command
        phase = self.phase
        self.tick += 1
        fraction = self.tick / DURATIONS[phase]
        above = self.touch + [0., 0., .020]
        lifted = self.touch + [0., 0., .013]
        shift = np.r_[self.shift, 0.]
        if phase == "clear":
            output = self.move(command, self.start + [0., 0., .012], self.initial_jaw)
        elif phase == "above":
            output = self.move(command, above, self.initial_jaw + (.95-self.initial_jaw)*fraction)
        elif phase == "lower":
            output = self.move(command, self.touch, .95)
        elif phase == "close":
            jaw = .95 + (HOLD_JAW-.95)*fraction
            output = self.move(command, self.touch, jaw, max(jaw, .24))
        elif phase == "lift":
            output = self.move(command, lifted, HOLD_JAW, measured[5])
        elif phase == "center":
            output = self.move(command, lifted + shift, HOLD_JAW, measured[5])
        elif phase == "seat":
            output = self.move(command, self.touch + shift, HOLD_JAW, measured[5])
        elif phase == "open":
            if self.tick == 1:
                self.release_posture = np.array(measured, copy=True)
            jaw = HOLD_JAW + (.85-HOLD_JAW)*fraction
            output = self.release_posture.copy()
            output[5] = jaw
        elif phase == "withdraw":
            if self.tick == 1:
                self.exit_target = pad(measured) + [0., 0., .020]
            output = self.move(command, self.exit_target, .85)
        else:
            output = command
        if self.tick == DURATIONS[phase]:
            if phase == "lift" and self.clear_views < 2:
                self.report["aborted_lateral_move"] = True
                self.begin("seat")
            elif phase == "check":
                final = [v["xy"] for v in self.recent if v is not None]
                self.report["rechecked_xy_m"] = np.median(final, axis=0).tolist() if final else None
                self.finish("rechecked")
            else:
                if phase == "lift":
                    # Closing and lifting can move the upper cube across the lower cube's
                    # center. The correction must use the newly measured signed offset.
                    xy = self.lift_xy
                    self.shift = -xy * min(1., .020 / max(np.linalg.norm(xy), 1e-8))
                    self.report["translation_m"] = self.shift.tolist()
                order = tuple(DURATIONS)
                self.begin(order[order.index(phase) + 1])
                if self.phase == "check":
                    self.recent.clear()
        return output
