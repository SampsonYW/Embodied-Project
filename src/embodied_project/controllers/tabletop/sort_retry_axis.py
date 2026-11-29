"""Check the right retry's two finger sweeps against a second RGB-localized cube."""
from functools import lru_cache
from xml.etree import ElementTree

import cv2
import numpy as np

from embodied_project.rig import CUBE_HALF_SIZE_M, SO101_URDF
from embodied_project.controllers.gripper_geometry import jaw_joint, pad_midpoint_in_gripper
from embodied_project.controllers.tabletop.geometry import reachable_hover


# Bound the unsampled distance on each collision surface and between successive poses.
CELL = .002
TRIANGLE_SPACING = .003
PATH_SPACING = .004
MARGIN = np.sqrt(3.)*CELL + TRIANGLE_SPACING + PATH_SPACING/2


def _triangles(path):
    data = path.read_bytes()
    if data.startswith(b"solid"):
        vertices = [line.split()[1:] for line in data.splitlines() if line.lstrip().startswith(b"vertex")]
        return np.array(vertices, dtype=float).reshape(-1, 3, 3)
    stl = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("flags", "<u2")])
    return np.frombuffer(data, stl, offset=84)["vertices"].astype(float)


def _surface(triangles):
    edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    counts = np.maximum(1, np.ceil(edges.max(axis=1)/TRIANGLE_SPACING).astype(int))
    samples = []
    for n in np.unique(counts):
        parts = triangles[counts == n]
        u, v = np.triu_indices(n+1)
        u, v = u/n, (n-v)/n
        weights = np.stack([1-u-v, u, v], axis=1)
        samples.append((weights @ parts).reshape(-1, 3))
    points = np.concatenate(samples)
    cells = np.floor(points/CELL).astype(int)
    cells -= cells.min(axis=0)
    _, first = np.unique(np.ravel_multi_index(cells.T, cells.max(axis=0)+1), return_index=True)
    return points[first]


@lru_cache(maxsize=1)
def _geometry():
    robot = ElementTree.parse(SO101_URDF).getroot()
    surfaces = []
    for name in ("gripper_link", "moving_jaw_so101_v1_link"):
        parts = []
        for body in robot.findall(f"link[@name='{name}']/collision"):
            origin, mesh = body.find("origin"), body.find("geometry/mesh")
            xyz = np.fromstring(origin.get("xyz"), sep=" ")
            rpy = np.fromstring(origin.get("rpy"), sep=" ")
            rx, ry, rz = (cv2.Rodrigues(axis*angle)[0] for axis, angle in zip(np.eye(3), rpy, strict=True))
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            parts.append((_triangles(SO101_URDF.parent / mesh.get("filename"))*scale) @ (rz@ry@rx).T + xyz)
        surfaces.append(_surface(np.concatenate(parts)))
    return tuple(surfaces)


def _sweep(model, start, goal, neighbor):
    fixed, moving = _geometry()
    offset, rest, axis = jaw_joint()
    moving_radius = np.linalg.norm(moving, axis=1).max()
    hand_radius = max(np.linalg.norm(fixed, axis=1).max(), np.linalg.norm(offset) + moving_radius)
    radii = [hand_radius + sum(np.linalg.norm(o[:3, 3]) for o in model.origins[j+1:5]) for j in range(5)]
    length_bound = np.dot(np.abs(goal-start), [*radii, moving_radius])
    n = max(1, int(np.ceil(length_bound/PATH_SPACING)))
    # These finite cylinders respectively fit inside and contain every upright cube yaw.
    radii_xy = CUBE_HALF_SIZE_M*np.array([1., np.sqrt(2.)])
    minimum = np.full(3, np.inf)
    for fraction in np.linspace(0., 1., n+1):
        q = start + fraction*(goal-start)
        pose = model.gripper(q)
        mobile = moving @ (rest @ cv2.Rodrigues(axis*q[5])[0]).T + offset
        world = np.concatenate((fixed, mobile)) @ pose[:3, :3].T + pose[:3, 3]
        minimum[2] = min(minimum[2], world[:, 2].min())
        height = np.abs(world[:, 2]-CUBE_HALF_SIZE_M)-CUBE_HALF_SIZE_M
        # Discard points above the block once they cannot improve either bound.
        keep = height <= max(MARGIN, minimum[0])
        if keep.any():
            radius = np.linalg.norm(world[keep, :2]-neighbor, axis=1)
            h = height[keep]
            for i, r in enumerate(radii_xy):
                d = radius-r
                signed = np.hypot(np.maximum(d, 0.), np.maximum(h, 0.)) + np.minimum(np.maximum(d, h), 0.)
                minimum[i] = min(minimum[i], signed.min())
    return minimum


def select_axis(model, measured, motions, heading, neighbor, width_angle, adapt_hover):
    """Keep the original unless a surface enters the neighbor and a bounded alternate clears it."""
    neighbor = np.asarray(neighbor, float)
    report = {"neighbor_xy_m": neighbor.tolist(), "selected_quarter_turn": 0, "candidates": {}}
    if neighbor.shape != (2,) or not np.isfinite(neighbor).all():
        return 0, report
    best_clearance = 0.
    for turn in (0, -1, 1):
        q = np.asarray(measured)
        minimum = np.full(3, np.inf)
        try:
            for phase, move in enumerate(motions[:4]):
                jaw = q[5] if phase == 3 else move.opening
                tool = pad_midpoint_in_gripper(max(jaw, width_angle))
                def solve(xyz):
                    return model.grasp_face(xyz, heading, move.opening, q, tool, quarter_turn=turn)
                if adapt_hover and phase in (0, 3):
                    target = reachable_hover(solve, move.xyz, {}, "right", phase)
                else:
                    target = solve(move.xyz)
                if turn and phase == 0 and np.max(np.abs(target-q))/move.steps > .5:
                    raise ValueError("Wrist alignment would exceed the 10 rad/s joint speed at 20 Hz")
                minimum = np.minimum(minimum, _sweep(model, q, target, neighbor))
                q = target
        except ValueError as exc:
            report["candidates"][str(turn)] = {"infeasible": str(exc)}
            if not turn:
                break
            continue
        inner, outer, floor = minimum
        report["candidates"][str(turn)] = dict(inner_clearance_m=float(inner), outer_clearance_m=float(outer),
                                               table_clearance_m=float(floor))
        if not turn and inner > 0:
            break
        if turn and outer > max(MARGIN, best_clearance) and floor > MARGIN:
            best_clearance, report["selected_quarter_turn"] = outer, turn
    return report["selected_quarter_turn"], report


def clear_descent(model, measured, target, neighbor):
    _, neighbor_clearance, table_clearance = _sweep(model, np.asarray(measured), target, neighbor)
    return min(neighbor_clearance, table_clearance) > MARGIN
