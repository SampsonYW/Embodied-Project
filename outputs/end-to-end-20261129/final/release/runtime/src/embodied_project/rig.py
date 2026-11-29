"""Nominal course hardware geometry, shared by calibrated policies and simulation."""
from .workspace import PROJECT_ROOT

TABLE = (-0.024, 0.576, -0.900, 0.300)
LEFT_BASE_XYZ = (0.0, 0.18, 0.0)
LIFT_CELL = (0.144, 0.308, -0.262, -0.096)
CENTER_CELL = (0.144, 0.308, -0.078, 0.078)
LEFT_CELL = (0.144, 0.308, 0.096, 0.262)
RIGHT_BASE_XYZ = (0.0, -0.18, 0.0)
CUBE_HALF_SIZE_M = 0.015
SO101_URDF = PROJECT_ROOT / "assets/robots/so101/so101.urdf"

# Black tape is 18 mm wide. It marks three adjacent work cells.
TAPE = (
    (0.126, 0.144, -0.280, 0.280),
    (0.308, 0.326, -0.280, 0.280),
    (0.144, 0.308, -0.280, -0.262),
    (0.144, 0.308, 0.262, 0.280),
    (TABLE[0], 0.326, -0.096, -0.078),
    (TABLE[0], 0.326, 0.078, 0.096),
    (TABLE[0], TABLE[1], -0.318, -0.300),
)
