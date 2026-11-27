"""Gate Sort transport on a confirmed pickup by the active arm."""

from .sort_grasp import SortGraspCheck


class SortPickup:
    horizon = 400
    grace = 4

    def __init__(self):
        self.reset()

    def reset(self):
        self.clock = 0
        self.checks = {}
        self.report = {}
        self.wait = 0

    def cameras(self, phase):
        if phase and phase[1] == 3 and SortGraspCheck.wants_frame(phase[2] + self.wait, phase[3]):
            return ("front", phase[0] + "_wrist")
        return ()

    def advance(self, planner, sensor, obs):
        """Return True to hold this physical tick without advancing the planner."""
        phase = planner.motion_phase
        self.clock += 1
        if not phase or phase[1] != 3:
            return False
        arm, _, tick, duration = phase
        if arm not in self.checks:
            self.checks[arm] = SortGraspCheck(arm)
        check = self.checks[arm]
        log = self.report.setdefault(arm, {"retries": 0, "attempts": []})
        verdict = check.observe(sensor, obs, tick + self.wait, duration)
        log["latest"] = check.diagnostics
        last = tick == duration - 1
        if verdict == "uncertain" and last and self.wait < self.grace:
            self.wait += 1
            return True
        if verdict == "miss" or (last and verdict != "carried"):
            branch = planner.handle_grasp_miss(arm, remaining_steps=self.horizon - self.clock + 1)
            log["attempts"].append(dict(step=self.clock, lift_tick=tick, verdict=verdict, next=branch))
            self.wait = 0
            self.checks.pop(arm)
            if branch == "retry":
                log["retries"] += 1
            return False
        if last:
            log["attempts"].append(dict(step=self.clock, lift_tick=tick, verdict=verdict, next="transport"))
            self.checks.pop(arm)
            self.wait = 0
        return False
