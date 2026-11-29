"""Assemble the tower in the middle cell, then lift it in place by the base."""
from dataclasses import dataclass

import numpy as np

from .placement import PlacementEnv, PlacementConfig
from embodied_project.rig import CENTER_CELL, LIFT_CELL


@dataclass(frozen=True)
class TowerTaskConfig(PlacementConfig):
    center_tolerance_m: float = 0.006
    max_episode_steps: int | None = 700
    success_hold_steps: int = 20
    lift_clearance_m: float = 0.03
    max_lateral_shift_m: float = 0.02

    def __post_init__(self):
        super().__post_init__()
        if self.lift_clearance_m <= 0 or self.max_lateral_shift_m <= 0:
            raise ValueError("Tower lift clearance and lateral tolerance must be positive")


class TowerEnv(PlacementEnv):
    start_cell = LIFT_CELL
    config_type = TowerTaskConfig
    task_id = "tower"
    requires_settled_release = False
    prompt = "Place green in the middle cell, stack red on top, then lift and hold the tower by its base."

    def _reset_task(self, region=None):
        super()._reset_task(region)
        self.stage = "base"
        self.lift_origin = None

    def _placement(self, red, green, contacts):
        cfg = self.task_config
        ground = self.tabletop.ground
        support = frozenset((self.red_cube, self.green_cube))
        on_table = frozenset((self.green_cube, ground)) in contacts
        touching_red = any(self.red_cube in pair and pair != support for pair in contacts)
        holding_base = any(self.green_cube in pair and pair != support and ground not in pair
                           for pair in contacts)
        offset = np.linalg.norm(red[:2, 3] - green[:2, 3])
        height = red[2, 3] - green[2, 3]
        intact = (support in contacts and offset < cfg.cube_half_size_m
                  and abs(height - 2 * cfg.cube_half_size_m) < 0.005)
        clearance = green[2, 3] - cfg.cube_half_size_m * np.abs(green[2, :3]).sum()
        green_in_goal = self._in_cell(green, CENTER_CELL)
        in_goal = green_in_goal and self._in_cell(red, CENTER_CELL)
        seated = intact and offset <= cfg.center_tolerance_m and on_table
        if not green_in_goal or (self.stage == "stack" and not on_table):
            self.stage = "base"
            self.lift_origin = None
        elif on_table and support not in contacts and not holding_base:
            self.stage = "stack"
            self.lift_origin = None
        elif self.stage == "stack" and in_goal and seated and not touching_red and not holding_base:
            self.stage = "pick"
            self.lift_origin = green[:2, 3].copy()

        elevated = False
        if self.lift_origin is not None:
            shift = np.linalg.norm(green[:2, 3] - self.lift_origin)
            if not intact or not in_goal or shift > cfg.max_lateral_shift_m:
                self.stage = "base"
                self.lift_origin = None
            else:
                elevated = (holding_base and not touching_red and not on_table
                            and clearance >= cfg.lift_clearance_m)
                self.stage = "hold" if elevated else "pick"

        metrics = dict(center_offset_m=float(offset), stack_supported=on_table and support in contacts,
                       stage=self.stage, clearance_m=float(clearance), in_target=in_goal,
                       tower_intact=intact, base_held=holding_base, touching_red=touching_red)
        return elevated, metrics
