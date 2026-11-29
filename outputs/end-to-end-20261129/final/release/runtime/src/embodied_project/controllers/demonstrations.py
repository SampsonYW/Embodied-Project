"""Reference joint trajectories, shared by keyboard control and headless collection."""
from .placement_waypoints import SORT, STACK
from .scripted_lift import LIFT_TRAJECTORY
from .tower_waypoints import TOWER, TOWER_SEED
from .trajectory import JointTrajectory, TrajectoryPolicy

DEMOS = {"lift": LIFT_TRAJECTORY, "stack": JointTrajectory(0, 0.78, STACK),
         "sort": JointTrajectory(0, 0.78, SORT), "tower": JointTrajectory(TOWER_SEED, 0.78, TOWER)}


def demonstration_policy(task):
    return TrajectoryPolicy(DEMOS[task])
