"""Right-arm red-on-green stacking in the right work cell."""
from dataclasses import dataclass

import numpy as np

from .placement import PlacementConfig, PlacementEnv
from embodied_project.rig import LIFT_CELL


@dataclass(frozen=True)
class StackTaskConfig(PlacementConfig):
    center_tolerance_m: float = 0.006


class StackEnv(PlacementEnv):
    config_type = StackTaskConfig
    task_id = "stack"
    prompt = "Stack the red cube centrally on the green cube."
    start_cell = LIFT_CELL

    def _placement(self, red, green, contacts):
        offset = np.linalg.norm(red[:2, 3] - green[:2, 3])
        supported = (frozenset((self.green_cube, self.tabletop.ground)) in contacts and
                     frozenset((self.red_cube, self.green_cube)) in contacts)
        height = red[2, 3] - green[2, 3]
        stacked = (supported and offset <= self.task_config.center_tolerance_m and
                   abs(height - 2 * self.task_config.cube_half_size_m) < 0.003)
        return stacked, {"center_offset_m": float(offset), "stack_supported": supported}
