"""Physical task metrics recorded by the simulation demonstration collector."""

import numpy as np

from embodied_project.controllers.tabletop.geometry import cell_center
from embodied_project.rig import LEFT_CELL, LIFT_CELL


def shaped_return(task, success, metrics, peak):
    score = 4.0 * success
    if task == "lift":
        return score + min(1., peak / 0.06) + 0.1 * metrics["max_simultaneous_contacting_fingers"]
    if task == "stack":
        closeness = np.exp(-metrics["center_offset_m"] / 0.025)
        return score + min(1., peak / 0.07) * 0.5 + closeness + 0.4 * metrics["stack_supported"]
    for name, cell in (("red", LIFT_CELL), ("green", LEFT_CELL)):
        distance = np.linalg.norm(metrics[name + "_position_m"][:2] - cell_center(cell))
        score += metrics[name + "_in_target"] + 0.3 * np.exp(-distance / 0.08)
    return score
