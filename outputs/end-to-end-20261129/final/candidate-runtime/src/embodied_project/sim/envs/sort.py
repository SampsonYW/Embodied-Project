"""Dual-arm sorting from the middle cell into the two outer cells."""
from dataclasses import dataclass

from embodied_project.rig import LEFT_BASE_XYZ
from .placement import PlacementConfig, PlacementEnv
from embodied_project.rig import CENTER_CELL, LEFT_CELL, LIFT_CELL
from embodied_project.sim.settings import ArmPlacement


@dataclass(frozen=True)
class SortTaskConfig(PlacementConfig):
    left_arm_placement: ArmPlacement = ArmPlacement(LEFT_BASE_XYZ)
    red_target: tuple = LIFT_CELL
    green_target: tuple = LEFT_CELL


class SortEnv(PlacementEnv):
    config_type = SortTaskConfig
    task_id = "sort"
    prompt = "Sort the red and green cubes into their designated target cells."
    start_cell = CENTER_CELL

    def _placement(self, red, green, contacts):
        r = self._in_cell(red, self.task_config.red_target)
        g = self._in_cell(green, self.task_config.green_target)
        on_table = all(frozenset((cube, self.tabletop.ground)) in contacts
                       for cube in (self.red_cube, self.green_cube))
        return r and g and on_table, {"red_in_target": bool(r), "green_in_target": bool(g)}
