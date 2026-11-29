"""Bounded Cartesian correction with the SO-101 wrist Jacobian."""
import numpy as np

from embodied_project.controllers.tabletop.geometry import kinematics
from embodied_project.conventions import CONTACT_STEP_LIMIT_RAD as LIMITS_RAD


def translated_command(arm, nominal, local_point, displacement):
    """Move a point on the commanded wrist pose, preserving its orientation and joint bounds."""
    result = np.array(nominal, copy=True)
    shift = np.asarray(displacement, dtype=float)
    length = np.linalg.norm(shift)
    if length < 1e-7:
        return result
    shift = shift * min(1., .015 / length)
    model = kinematics(arm)
    pose = model.gripper(nominal)
    point = pose[:3, 3] + pose[:3, :3] @ local_point
    jac = np.empty((3, 5))
    angular = np.empty_like(jac)
    for j in range(5):
        q = np.array(nominal, dtype=float, copy=True)
        q[j] += .001
        other = model.gripper(q)
        jac[:, j] = (other[:3, 3] + other[:3, :3] @ local_point - point) / .001
        skew = other[:3, :3] @ pose[:3, :3].T
        angular[:, j] = np.array([skew[2, 1] - skew[1, 2], skew[0, 2] - skew[2, 0],
                                  skew[1, 0] - skew[0, 1]]) / .002
    # Orientation changes cost 4 cm/rad; damping also limits ill-conditioned poses.
    normal = jac.T @ jac + .04**2 * angular.T @ angular + .01**2 * np.eye(5)
    change = np.linalg.solve(normal, jac.T @ shift)
    change /= max(1., np.max(np.abs(change) / LIMITS_RAD[:5]))
    result[:5] = np.clip(result[:5] + change, model.limits[0, :5], model.limits[1, :5])
    return result
