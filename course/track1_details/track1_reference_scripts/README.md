# Track 1 reference scripts

These are course examples for the SO-101 Track 1 project. They demonstrate robot
loading, camera setup, image calibration/distortion, and the evaluation interface.
They are reference material; teams may use other simulators and methods.

```
track1_reference_scripts/
├── scripts/
│   ├── robot.py          Load the SO-101 URDF and mount a wrist camera in Sapien
│   ├── front_camera.py   Render an example front-camera image in Sapien
│   ├── calibration.py    Estimate front-camera intrinsic parameters
│   ├── undistort.py      Undistort the example real-camera image
│   ├── distort.py        Add real-camera distortion to a simulated image
│   └── dummy_eval.py     Example policy/evaluation interface
├── assets/SO101/         URDF, SRDF, and mesh/CAD assets
├── calibration/
│   ├── images/           Checkerboard images for camera calibration
│   └── robot_joints/    Example joint-calibration JSON files
├── examples/             Camera images and undistortion examples
└── requirements.txt      Python packages used across the examples
```

Install dependencies in a suitable Python environment with
`pip install -r requirements.txt`. From this directory, for example, run
`python scripts/robot.py`, `python scripts/front_camera.py`, or
`python scripts/undistort.py`. The scripts locate the bundled assets and example
images relative to this directory, so they can also be launched from another
working directory. Sapien examples require a compatible graphics environment.

`dummy_eval.py` illustrates the observation/action interface; it is not a
real-hardware driver. The calibration JSON files are examples from the original
package and may not match a particular robot. See the Track 1 Details handout
for the course requirements and real-robot settings.
