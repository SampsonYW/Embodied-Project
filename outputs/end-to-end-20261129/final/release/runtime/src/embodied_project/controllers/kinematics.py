"""SO-101 forward kinematics and tabletop grasp IK in world metres/radians."""
from xml.etree import ElementTree

import cv2
import numpy as np

from embodied_project.conventions import JOINT_NAMES


class ArmKinematics:
    def __init__(self, urdf, world_from_base):
        self.base = np.array(world_from_base)
        joints = {j.attrib["name"]: j for j in ElementTree.parse(urdf).getroot().findall("joint")}
        self.origins, self.axes, limits = [], [], []
        for name in (*JOINT_NAMES[:5], "gripper_camera_joint"):
            joint = joints[name]
            origin = joint.find("origin")
            r, p, y = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            rx, ry, rz = (cv2.Rodrigues(axis * angle)[0] for axis, angle in zip(np.eye(3), (r, p, y)))
            transform = np.eye(4)
            transform[:3, :3] = rz @ ry @ rx
            transform[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            self.origins.append(transform)
            if name in JOINT_NAMES:
                self.axes.append(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
        for name in JOINT_NAMES:
            limit = joints[name].find("limit")
            limits.append([float(limit.get("lower")), float(limit.get("upper"))])
        self.limits = np.array(limits).T

    def gripper(self, q):
        pose = self.base.copy()
        for origin, axis, angle in zip(self.origins, self.axes, q):
            pose = pose @ origin
            pose[:3, :3] = pose[:3, :3] @ cv2.Rodrigues(axis * angle)[0]
        return pose

    def grasp(self, xyz, heading, opening, seed, tool_point):
        return self.grasp_face(xyz, heading, opening, seed, tool_point, quarter_turn=0)

    def grasp_face(self, xyz, heading, opening, seed, tool_point, *, quarter_turn):
        # Preserve a downward approach if reachable. Near the wrist limit a
        # slightly inclined approach can realize the same grasp point.
        if quarter_turn not in (-1, 0, 1):
            raise ValueError("Expected the default square face or one adjacent face")
        shoulder = (self.base @ self.origins[0])[:3, 3]
        radial = np.arctan2(xyz[1] - shoulder[1], xyz[0] - shoulder[0])
        heading += (round((radial - heading) / (np.pi / 2)) + quarter_turn) * (np.pi / 2)
        for incline in (0, -5, -10, -15, -20, -25, -30, 5, 10):
            pitch = np.deg2rad(90 + incline)

            def forward(v):
                q = np.array([*v, pitch - v[1] - v[2], 0., opening])
                transform = self.gripper(q)
                yaw = np.arctan2(transform[1, 0], transform[0, 0])
                q[4] = heading - yaw
                transform = self.gripper(q)
                return transform[:3, :3] @ tool_point + transform[:3, 3], q

            v = np.asarray(seed[:3], dtype=float).copy()
            for _ in range(35):
                point, q = forward(v)
                error = xyz - point
                if np.linalg.norm(error) < 0.0004:
                    if np.all((q >= self.limits[0]) & (q <= self.limits[1])):
                        return q
                    break
                jac = np.column_stack([(forward(v + step)[0] - point) / 0.001 for step in np.eye(3)*0.001])
                change = np.linalg.lstsq(jac, error, rcond=1e-3)[0]
                v += change / max(1, np.max(np.abs(change)) / 0.2)
        raise ValueError(f"No feasible grasp pose at {np.round(xyz, 4)}")
