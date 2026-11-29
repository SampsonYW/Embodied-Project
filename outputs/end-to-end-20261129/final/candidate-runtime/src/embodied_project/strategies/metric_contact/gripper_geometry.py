"""SO-101 pad and attachment geometry from the measured jaw angle and fixed robot URDF."""
from functools import lru_cache
from xml.etree import ElementTree

import cv2
import numpy as np

from embodied_project.rig import SO101_URDF


# Each course pad landmark is expressed in its own articulated link frame.
PAD_POINTS = {"gripper_link": (-.009489, .003824, -.100844, 1.),
              "moving_jaw_so101_v1_link": (-.012036, -.075484, .014193, 1.)}


@lru_cache(maxsize=1)
def jaw_joint():
    joint = ElementTree.parse(SO101_URDF).getroot().find("joint[@name='gripper']")
    if (joint.find("parent").get("link") != "gripper_link"
            or joint.find("child").get("link") != "moving_jaw_so101_v1_link"):
        raise ValueError("Unexpected SO-101 jaw frame convention")
    origin = joint.find("origin")
    xyz = np.fromstring(origin.get("xyz"), sep=" ")
    rpy = np.fromstring(origin.get("rpy"), sep=" ")
    rx, ry, rz = (cv2.Rodrigues(axis * angle)[0] for axis, angle in zip(np.eye(3), rpy, strict=True))
    axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
    return xyz, rz @ ry @ rx, axis / np.linalg.norm(axis)


def pad_midpoint_in_gripper(jaw_rad):
    """Measured opening(s) → pad midpoint(s) in the gripper_link frame [metres]."""
    angle = np.asarray(jaw_rad, dtype=np.float64)[..., None]
    if not np.isfinite(angle).all():
        raise ValueError("Expected finite measured jaw angles in radians")
    xyz, origin_rotation, axis = jaw_joint()
    moving = np.asarray(PAD_POINTS["moving_jaw_so101_v1_link"][:3])
    fixed = np.asarray(PAD_POINTS["gripper_link"][:3])
    # Rotate the moving pad about the joint's own axis before applying its origin.
    rotated = (moving * np.cos(angle) + np.cross(axis, moving) * np.sin(angle)
               + axis * np.dot(axis, moving) * (1 - np.cos(angle)))
    return .5 * (fixed + xyz + rotated @ origin_rotation.T)


def attachment_in_gripper(wrist_relative, jaw_rad):
    """A learned cube-minus-pad offset becomes a cube offset from the rigid link origin."""
    relative = np.asarray(wrist_relative)
    midpoint = pad_midpoint_in_gripper(jaw_rad)
    if relative.shape != midpoint.shape or not np.isfinite(relative).all():
        raise ValueError("Expected one three-dimensional wrist offset per measured jaw angle")
    return midpoint + relative
