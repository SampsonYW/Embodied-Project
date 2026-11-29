"""Shared tabletop, lighting and front-camera setup."""

from __future__ import annotations

import numpy as np
import sapien

from embodied_project.sim.cameras import add_front_camera
from embodied_project.sim.settings import SimulationConfig
from embodied_project.rig import TABLE
from embodied_project.rig import TAPE


class TabletopScene:
    """Build task-independent scene elements once for all benchmarks."""

    def __init__(self, scene: sapien.Scene, config: SimulationConfig) -> None:
        self.scene = scene
        self.config = config

        xmin, xmax, ymin, ymax = TABLE
        table_pose = sapien.Pose(p=[(xmin + xmax) / 2, (ymin + ymax) / 2, -0.01])
        half_size = [(xmax - xmin) / 2, (ymax - ymin) / 2, 0.01]
        builder = scene.create_actor_builder()
        builder.add_box_collision(pose=table_pose, half_size=half_size)
        if config.enable_rendering:
            ground_material = sapien.render.RenderMaterial()
            ground_material.base_color = np.array(
                [0.78, 0.78, 0.76, 1.0], dtype=np.float32
            )
            ground_material.roughness = 0.8
            builder.add_box_visual(pose=table_pose, half_size=half_size, material=ground_material)
            tape_material = sapien.render.RenderMaterial()
            tape_material.base_color = [0.025, 0.025, 0.025, 1.0]
            for x0, x1, y0, y1 in TAPE:
                builder.add_box_visual(
                    pose=sapien.Pose(p=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0001]),
                    half_size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.0001],
                    material=tape_material,
                )
        self.ground = builder.build_static(name="tabletop")

        if config.enable_rendering:
            scene.set_ambient_light([0.35, 0.35, 0.35])
            scene.add_directional_light(
                direction=[-0.4, 0.2, -1.0],
                color=[2.0, 2.0, 2.0],
                shadow=True,
            )

            self.front_camera = add_front_camera(scene, config)
        else:
            self.front_camera = None
