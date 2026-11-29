"""Open-loop reference trajectory fitted to the native Lift seed-zero layout."""
from embodied_project.conventions import ARM_INDEX
from .trajectory import JointTrajectory

_RIGHT = ARM_INDEX["right"]
_ABOVE = (0.140420, -0.067230, 0.118326, 1.519706, 0.0, 1.0)
_AT_CUBE = (0.140421, 0.019309, 0.402684, 1.148809, 0.0, 1.0)
_CLOSED = 0.12

LIFT_TRAJECTORY = JointTrajectory(0, 0.75, (
    (_RIGHT, "移到方块上方", _ABOVE, 28),
    (_RIGHT, "下降", _AT_CUBE, 25),
    (_RIGHT, "夹紧", (*_AT_CUBE[:5], _CLOSED), 25),
    (_RIGHT, "抬升", (*_ABOVE[:5], _CLOSED), 36),
))
