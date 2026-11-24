"""CPU visualization of the Lift scene for the keyboard window."""

import itertools

import numpy as np
from PIL import Image, ImageDraw

from embodied_project.sim.layout import LIFT_CELL, TABLE, TAPE


class CollisionView:
    """Project the world's collision triangles into an orthographic tabletop view."""

    def __init__(self, base):
        self.meshes = []
        for index, link in enumerate(base.robots["right"].articulation.links):
            color = (75, 109, 133) if index % 2 == 0 else (133, 165, 177)
            for shape in link.collision_shapes:
                transform = shape.local_pose.to_transformation_matrix()
                vertices = shape.vertices * shape.scale
                vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
                self.meshes.append((link.entity, vertices, shape.triangles, color))

        half = base.task_config.cube_half_size_m
        corners = np.array(list(itertools.product((-half, half), repeat=3)))
        faces = []
        for axis in range(3):
            for side in (-half, half):
                a, b, c, d = np.flatnonzero(corners[:, axis] == side)
                faces.extend(((a, b, d), (a, d, c)))
        self.meshes.append((base.red_cube, corners, faces, (221, 62, 49)))
        self.origin = np.array((0.18, -0.18, 0.13))

    def frame(self, top):
        if top:
            right, up = np.array((0, -1, 0)), np.array((1, 0, 0))
            return self._render(right, up, np.array((0.20, 0, 0)), 820)
        return self.orbit_frame(63.435, 26.565, 1.0)

    def orbit_frame(self, azimuth_deg, elevation_deg, zoom):
        azimuth, elevation = np.deg2rad([azimuth_deg, elevation_deg])
        right = np.array((-np.sin(azimuth), np.cos(azimuth), 0))
        up = np.array((-np.cos(azimuth) * np.sin(elevation),
                       -np.sin(azimuth) * np.sin(elevation), np.cos(elevation)))
        return self._render(right, up, self.origin, 1180 * zoom)

    def _render(self, right, up, origin, scale):
        axes = np.stack((right, up, np.cross(right, up)))

        def project(points):
            return (points - origin) @ axes.T * [scale, -scale, 1] + [320, 210, 0]

        image = Image.new("RGB", (640, 420), "#eef2f3")
        draw = ImageDraw.Draw(image)
        for bounds, fill in [(TABLE, "#faf9f4"), (LIFT_CELL, "#e2ece4"),
                             *((strip, "#333738") for strip in TAPE)]:
            x0, x1, y0, y1 = bounds
            corners = ((x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0))
            draw.polygon(project(corners)[:, :2].ravel().tolist(), fill=fill)

        triangles, colors = [], []
        for entity, vertices, faces, color in self.meshes:
            transform = entity.get_pose().to_transformation_matrix()
            world = vertices @ transform[:3, :3].T + transform[:3, 3]
            tri = world[faces]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            light = np.abs(normals @ [0.25, -0.45, 0.85])
            colors.append(((0.55 + 0.45 * light[:, None]) * color).astype(int))
            triangles.append(project(world)[faces])
        triangles = np.concatenate(triangles)
        palette = np.concatenate(colors).tolist()
        points = triangles[:, :, :2].reshape(-1, 6).tolist()
        for idx in np.argsort(triangles[:, :, 2].mean(axis=1)):
            draw.polygon(points[idx], fill=tuple(palette[idx]))
        return image
