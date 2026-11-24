"""Tabletop rectangles (xmin, xmax, ymin, ymax), in world meters.

Track 1 real-world details, figures 2 and 4. +X points away from the bases,
+Y to the robot's left. The base centers are estimated 24 mm from the near edge.
"""

TABLE = (-0.024, 0.576, -0.900, 0.300)
LIFT_CELL = (0.144, 0.308, -0.262, -0.096)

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
