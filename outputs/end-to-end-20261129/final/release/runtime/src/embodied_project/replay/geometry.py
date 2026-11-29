"""Read-only orbit rendering, shared by live observers and offline replays."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class SceneGeometry:
    vertices: np.ndarray
    owners: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    rectangles: np.ndarray
    origin: np.ndarray
    scale: float

    def orbit(self, poses, azimuth_deg, elevation_deg, zoom, size=(640, 420)):
        azimuth, elevation = np.deg2rad([azimuth_deg, elevation_deg])
        right = (-np.sin(azimuth), np.cos(azimuth), 0)
        up = (-np.cos(azimuth) * np.sin(elevation),
              -np.sin(azimuth) * np.sin(elevation), np.cos(elevation))
        return self.render(poses, right, up, self.origin, self.scale * zoom, size)

    def render(self, poses, right, up, origin, scale, size=(640, 420)):
        axes = np.stack((right, up, np.cross(right, up)))
        width, height = size
        scale *= min(width / 640, height / 420)

        def project(points):
            return (points - origin) @ axes.T * [scale, -scale, 1] + [width / 2, height / 2, 0]

        image = Image.new("RGB", size, "#eef2f3")
        draw = ImageDraw.Draw(image)
        for index, (x0, x1, y0, y1) in enumerate(self.rectangles):
            corners = ((x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0))
            fill = ("#faf9f4", "#e2ece4")[index] if index < 2 else "#333738"
            draw.polygon(project(corners)[:, :2].ravel().tolist(), fill=fill)

        transforms = poses[self.owners]
        world = np.einsum("nij,nj->ni", transforms[:, :3, :3], self.vertices) + transforms[:, :3, 3]
        triangles = world[self.faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        light = np.abs(normals @ [0.25, -0.45, 0.85])
        palette = ((0.55 + 0.45 * light[:, None]) * self.colors).astype(int).tolist()
        projected = project(world)[self.faces]
        points = projected[:, :, :2].reshape(-1, 6).tolist()
        for i in np.argsort(projected[:, :, 2].mean(axis=1)):
            draw.polygon(points[i], fill=tuple(palette[i]))
        return image
