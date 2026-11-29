"""Read-only access to native scene geometry for observers and recorders."""
from itertools import product

import numpy as np

from embodied_project.replay.geometry import SceneGeometry


class CollisionView:
    """Bind static geometry to the simulation entities providing its current poses."""

    def __init__(self, base):
        from embodied_project.rig import LIFT_CELL, TABLE
        from embodied_project.rig import TAPE

        vertices, owners, faces, colors = [], [], [], []
        self.entities = []
        vertex_count = 0

        def add(entity, points, triangles, color):
            nonlocal vertex_count
            owners.append(np.full(len(points), len(self.entities), dtype=np.int32))
            self.entities.append(entity)
            vertices.append(points)
            faces.append(np.asarray(triangles, dtype=np.int32) + vertex_count)
            colors.append(np.tile(np.asarray(color, dtype=np.uint8), (len(triangles), 1)))
            vertex_count += len(points)

        for robot in base.robots.values():
            for index, link in enumerate(robot.articulation.links):
                color = (75, 109, 133) if index % 2 == 0 else (133, 165, 177)
                for shape in link.collision_shapes:
                    transform = shape.local_pose.to_transformation_matrix()
                    points = shape.vertices * shape.scale
                    add(link.entity, points @ transform[:3, :3].T + transform[:3, 3], shape.triangles, color)

        half = base.task_config.cube_half_size_m
        corners = np.array(list(product((-half, half), repeat=3)))
        cube_faces = []
        for axis in range(3):
            for side in (-half, half):
                a, b, c, d = np.flatnonzero(corners[:, axis] == side)
                cube_faces.extend(((a, b, d), (a, d, c)))
        add(base.red_cube, corners, cube_faces, (221, 62, 49))
        if hasattr(base, "green_cube"):
            add(base.green_cube, corners, cube_faces, (66, 161, 75))
        dual = len(base.robots) == 2
        self.geometry = SceneGeometry(
            np.concatenate(vertices).astype(np.float32), np.concatenate(owners),
            np.concatenate(faces), np.concatenate(colors),
            np.array([TABLE, getattr(base, "start_cell", LIFT_CELL), *TAPE]),
            np.array((0.18, 0 if dual else -0.18, 0.13)), 820 if dual else 1180,
        )

    def poses(self):
        return np.stack([entity.get_pose().to_transformation_matrix() for entity in self.entities])

    def orbit_frame(self, azimuth_deg, elevation_deg, zoom):
        return self.geometry.orbit(self.poses(), azimuth_deg, elevation_deg, zoom)

    def frame(self, top):
        if top:
            return self.geometry.render(self.poses(), (0, -1, 0), (1, 0, 0), np.array((0.20, 0, 0)), 820)
        return self.orbit_frame(63.435, 26.565, 1.0)
