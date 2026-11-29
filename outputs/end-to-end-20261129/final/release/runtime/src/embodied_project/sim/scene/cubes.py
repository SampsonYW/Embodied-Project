"""Dynamic tabletop blocks shared by the course tasks."""
import numpy as np
import sapien


def build_cube(scene, name, half, rendering):
    builder = scene.create_actor_builder()
    material = sapien.physx.PhysxMaterial(1.0, 0.85, 0.0)
    builder.add_box_collision(half_size=[half] * 3, material=material)
    if rendering:
        visual = sapien.render.RenderMaterial()
        visual.base_color = [0.9, 0.05, 0.04, 1] if name == "red" else [0.04, 0.7, 0.08, 1]
        visual.roughness = 0.65
        builder.add_box_visual(half_size=[half] * 3, material=visual)
    entity = builder.build(name=f"{name}_cube")
    body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    body.collision_shapes[0].contact_offset = 0.001
    return entity, body


def reset_cube(entity, body, xy, half, *, yaw_deg=0.0):
    half_angle = np.deg2rad(yaw_deg) / 2
    entity.set_pose(sapien.Pose([*xy, half], [np.cos(half_angle), 0, 0, np.sin(half_angle)]))
    body.set_linear_velocity(np.zeros(3))
    body.set_angular_velocity(np.zeros(3))
