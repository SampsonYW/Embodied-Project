"""Training-only semantic labels aligned to the latest RGB exposure of a camera."""
import cv2
import numpy as np

from embodied_project.perception.camera_model import front_sensor_map


CUBE_COLORS = ("red", "green")
VISIBILITY_SCHEMA = "zbuffer_cube_entity_and_shape_half_pixel_v1"


def cube_instances(scene, colors):
    """Resolve task object names to the renderer's entity and mesh segmentation channels."""
    from sapien.render import RenderBodyComponent

    instances = []
    for color in colors:
        name = color + "_cube"
        cube = getattr(scene, name, None)
        if color not in CUBE_COLORS or cube is None or cube.name != name:
            raise ValueError(f"Missing or mismatched named cube {name}")
        body = cube.find_component_by_type(RenderBodyComponent)
        if body is None or body.is_render_id_disabled or len(body.render_shapes) != 1:
            raise ValueError(f"Expected one segmented visual box on {name}")
        instances.append((color, int(cube.per_scene_id), int(body.render_shapes[0].per_scene_id)))
    for column in (1, 2):
        ids = [r[column] for r in instances]
        if len(set(ids)) != len(ids) or any(i <= 0 for i in ids):
            raise ValueError("Cube segmentation IDs must be distinct and non-background in each channel")
    return tuple(instances)


def cube_labels(env, camera, *, instances=None):
    """Read visible surfaces from the most recent exposure; this never renders a new picture."""
    scene = env.unwrapped
    picture = scene.cameras[camera].get_picture("Segmentation")
    if picture.ndim != 3 or picture.shape[2] < 2 or picture.dtype.kind not in "iu":
        raise ValueError(f"Expected integer mesh and entity segmentation channels on {camera}")
    ids = picture[..., 1]
    labels = np.zeros(ids.shape, dtype=np.uint8)
    if instances is None:
        instances = [(color, cube.per_scene_id, None) for color in CUBE_COLORS
                     if (cube := getattr(scene, color + "_cube", None)) is not None]
    for color, entity_id, shape_id in instances:
        mask = ids == entity_id
        if shape_id is not None and not np.array_equal(picture[..., 0] == shape_id, mask):
            raise ValueError(f"{camera} segmentation entity and mesh disagree for {color}")
        labels[mask] = 1 + CUBE_COLORS.index(color)
    height, width = ids.shape
    if camera == "front" and scene.sim_config.front_camera_fov_y_deg is None:
        return cv2.remap(labels, front_sensor_map(width, height), None, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_REPLICATE)
    return labels


def input_mask(labels, color, hw):
    """One visible mask on the RGB input grid and its exposed area in equivalent pixels."""
    coverage = cv2.resize((labels == 1 + CUBE_COLORS.index(color)).astype(np.float32),
                          tuple(reversed(hw)), interpolation=cv2.INTER_AREA)
    return coverage >= .5, np.float32(coverage.sum())


def front_cube_labels(env):
    return cube_labels(env, "front")
