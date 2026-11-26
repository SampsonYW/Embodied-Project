"""Nominal robot kinematics shared by the tabletop motion controllers."""
from functools import lru_cache

import numpy as np

from embodied_project.controllers.kinematics import ArmKinematics
from embodied_project.rig import LEFT_BASE_XYZ, RIGHT_BASE_XYZ, SO101_URDF

BASES = {"left": LEFT_BASE_XYZ, "right": RIGHT_BASE_XYZ}


def cell_center(cell):
    return np.array([(cell[0] + cell[1]) / 2, (cell[2] + cell[3]) / 2])


@lru_cache(maxsize=2)
def kinematics(arm):
    transform = np.eye(4)
    transform[:3, 3] = BASES[arm]
    return ArmKinematics(SO101_URDF, transform)
