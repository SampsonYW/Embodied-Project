from types import SimpleNamespace
import json

import cv2
import numpy as np
import pytest

from embodied_project.perception import front_projection_audit as projection
from embodied_project.sim import labels
from embodied_project.sim.camera_effects import radial_warp
from embodied_project.strategies.metric_contact import vision_collect as collect
from embodied_project.tasks import TASKS


def pose(x=0., y=0.):
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, .015)
    return SimpleNamespace(to_transformation_matrix=lambda: matrix)


def cube(color, entity_id, shape_id, x):
    visual = SimpleNamespace(is_render_id_disabled=False, render_shapes=[SimpleNamespace(per_scene_id=shape_id)])
    return SimpleNamespace(name=color+"_cube", per_scene_id=entity_id,
                           find_component_by_type=lambda _: visual, get_pose=lambda: pose(x, .01))


class RecordedCamera:
    def get_global_pose(self):
        return pose()

    def __init__(self, picture):
        self.picture = picture
        self.exposures = self.reads = 0

    def get_picture(self, kind):
        assert kind == "Segmentation" and self.exposures == self.reads+1
        self.reads += 1
        return self.picture


def mock_scene(task, picture):
    cfg = SimpleNamespace(cube_half_size_m=.015)
    scene = SimpleNamespace(task_config=cfg, sim_config=SimpleNamespace(front_camera_fov_y_deg=40.),
                            red_cube=cube("red", 37, 8, .04), cameras={}, robots={})
    if task != "lift":
        scene.green_cube = cube("green", 5, 21, -.03)
    for camera in TASKS[task].cameras:
        scene.cameras[camera] = RecordedCamera(picture.copy())
    for arm in TASKS[task].arms:
        links = [SimpleNamespace(name=link, entity_pose=pose()) for link in collect.PAD_POINTS]
        scene.robots[arm] = SimpleNamespace(articulation=SimpleNamespace(links=links))

    def capture(cameras):
        result = {}
        for camera in cameras:
            source = scene.cameras[camera]
            source.exposures += 1
            rgb = np.zeros((*picture.shape[:2], 3), np.uint8)
            rgb[..., 0] = 255 * (source.picture[..., 1] == 37)
            rgb[..., 1] = 255 * (source.picture[..., 1] == 5)
            result[camera] = rgb
        return result

    scene.capture_images = capture
    return scene


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
def test_one_exposure_per_camera_has_independent_masks_for_target_and_neighbor(task, monkeypatch):
    picture = np.zeros((192, 256, 4), np.uint32)
    picture[4:10, 8:14, :2] = (8, 37)  # Fully exposed red initially covers nine network pixels.
    picture[4:6, 8:10, :2] = (61, 63)  # Opaque foreground hides one of those pixels.
    if task != "lift":
        picture[30, 45, :2] = (21, 5)  # Green occupies a quarter of one network pixel.
    scene = mock_scene(task, picture)
    planner = SimpleNamespace(estimator=None, needs_image=True, motion_phase=None)
    state = {"joint_position": np.zeros((2, 6), np.float32)}
    sampled = SimpleNamespace(task=task, policy=SimpleNamespace(planner=planner), env=SimpleNamespace(unwrapped=scene),
                              pads=dict.fromkeys(TASKS[task].arms, ()), reset=lambda seed: (
                                  SimpleNamespace(optics={}), None, state, {"success": False}))
    monkeypatch.setattr(collect, "contacting_pads", lambda *_: 0)
    out = collect.collect_scene(sampled, collect.Labels(sampled), 17, use_actor=False, roll_in="nominal",
                               initial_only=True, local_stride=3, transit_stride=12)
    assert out["visibility_schema"] == labels.VISIBILITY_SCHEMA
    assert out["colors"] == (["red"] if task == "lift" else ["red", "green"])
    assert out["front_mask_bits"].shape == (1, len(out["colors"]), 96, 16)
    for camera in scene.cameras.values():
        assert camera.exposures == camera.reads == 1
    decoded = np.unpackbits(out["front_mask_bits"], axis=-1)
    np.testing.assert_array_equal(decoded.any(axis=(-1, -2)), out["front_visible"])
    assert decoded[0, 0, 2, 4] == 0 and decoded[0, 0].sum() == 8
    np.testing.assert_array_equal(decoded[0, 0], out["front"][0, 0] >= 128)
    np.testing.assert_array_equal(out["cube_entity_ids"], [37] if task == "lift" else [37, 5])
    np.testing.assert_array_equal(out["cube_shape_ids"], [8] if task == "lift" else [8, 21])
    np.testing.assert_allclose(out["cube_world_pose_m"][..., :2, 3], out["front_xy"])
    np.testing.assert_allclose(out["front_camera_world_pose_m"][0], pose().to_transformation_matrix())
    np.testing.assert_array_equal(out["front_raw_hw"], [[192, 256]])
    np.testing.assert_array_equal(out["front_radial_k1"], [0.])
    assert out["phase"].tolist() == [-1] and out["seed"].tolist() == [17]
    assert out["front_area_px"][0, 0] == 8
    if task != "lift":
        assert not out["front_visible"][0, 1] and out["front_area_px"][0, 1] == .25
        assert out["front"][0, 1].max() == 64
        np.testing.assert_allclose(out["front_xy"][0], [[.04, .01], [-.03, .01]])


def test_projection_audit_distinguishes_position_and_depth():
    rays = np.array([[1., 0., 0.], [1., .4, 0.], [-1., 0., 0.]])
    cube_pose = np.eye(4)
    cube_pose[:3, 3] = (.12, 0., 0.)
    np.testing.assert_array_equal(projection.box_mask(np.zeros(3), rays, cube_pose), [True, False, False])
    cube_pose[1, 3] += .05
    np.testing.assert_array_equal(projection.box_mask(np.zeros(3), rays, cube_pose), [False, True, False])


def test_projection_audit_rejects_xy_inconsistent_with_the_wrist(tmp_path, monkeypatch):
    path = tmp_path / "scene.npz"
    np.savez(path, task="lift", seed=[11], strength=[0.], front_xy=np.zeros((1, 1, 2)))
    monkeypatch.setattr(projection, "sample_world_centres", lambda _: np.array([[[.002, 0., .015]]]))
    with pytest.raises(ValueError, match="wrist-derived world centre"):
        projection.inspect(path)


def test_empty_foreground_and_independently_verified_color_ids():
    picture = np.zeros((96, 128, 4), np.uint32)
    picture[..., :2] = (90, 91)  # Only an unrelated foreground object is exposed.
    scene = mock_scene("stack", picture)
    env = SimpleNamespace(unwrapped=scene)
    instances = labels.cube_instances(scene, ("red", "green"))
    scene.capture_images(("front",))
    masks, areas = collect.visible_masks(env, "front", {}, instances, (96, 128))
    assert not masks.any() and not areas.any()
    scene.cameras["front"].picture[1, 1, :2] = (21, 37)  # The red entity has the green mesh ID.
    scene.capture_images(("front",))
    with pytest.raises(ValueError, match="entity and mesh disagree"):
        collect.visible_masks(env, "front", {}, instances, (96, 128))
    scene.red_cube.name = "green_cube"
    with pytest.raises(ValueError, match="mismatched named cube"):
        labels.cube_instances(scene, ("red", "green"))
    scene.red_cube.name = "red_cube"
    scene.green_cube.per_scene_id = 37
    with pytest.raises(ValueError, match="distinct"):
        labels.cube_instances(scene, ("red", "green"))


def test_front_calibration_and_case_warp_precede_area_downsampling(monkeypatch):
    picture = np.zeros((192, 256, 4), np.uint32)
    picture[:30, :12, :2] = (8, 37)
    scene = mock_scene("lift", picture)
    scene.sim_config.front_camera_fov_y_deg = None
    y, x = np.mgrid[:192, :256].astype(np.float32)
    warp = np.stack((x-5, y), axis=-1)  # At the border RGB replicates the edge.
    monkeypatch.setattr(labels, "front_sensor_map", lambda *_: warp)
    k1 = -.18
    scene.capture_images(("front",))
    masks, areas = collect.visible_masks(SimpleNamespace(unwrapped=scene), "front", {"front": {"radial_k1": k1}},
                                         labels.cube_instances(scene, ("red",)), (192, 256))
    expected = cv2.remap((picture[..., 1] == 37).astype(np.uint8), warp, None, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_REPLICATE)
    expected = radial_warp(expected, k1, cv2.INTER_NEAREST).astype(np.float32)
    coverage = expected.reshape(96, 2, 128, 2).mean(axis=(1, 3))
    np.testing.assert_array_equal(masks[0], coverage >= .5)
    assert areas[0] == pytest.approx(coverage.sum())


def test_deployed_observations_and_attempts_follow_the_actual_command(monkeypatch):
    before = [None, ("right", 3, 0, 3), ("right", 3, 1, 3), ("right", 9, 1, 3),
              ("right", 4, 1, 8), ("left", 3, 0, 3)]
    case = SimpleNamespace(layout_seed=101, actuator_seed=17, scene={"yaw": .1}, mounts={}, optics={})
    scene = mock_scene("sort", np.zeros((96, 128, 4), np.uint32))
    t = 0
    prepared = []
    class Planner:
        @property
        def motion_phase(self):
            return before[t]

        @property
        def needs_image(self):
            return t == 0

    class Actor:
        planner = Planner()
        diagnostics = {"sort_grasp": {"right": {"retries": 0}}}
        last_motion_phase = None

        @property
        def required_cameras(self):
            if t == 0:
                return ("front",)
            if before[t][1] == 3:
                return ("front", before[t][0] + "_wrist")
            return ()

        def prepare(self, obs):
            assert set(obs["images"]) == set(self.required_cameras)
            assert set(obs) == {"images", "camera_mask", "joint_position"}
            prepared.append(t)
            self.obs = obs
            self.last_motion_phase = ("right", 9, 0, 3) if t == 2 else before[t]
            if t == 2:
                self.diagnostics["sort_grasp"]["right"]["retries"] = 1

        def act(self, obs):
            assert self.obs is obs
            return t + 1

    def state():
        return {"joint_position": np.full((2, 6), t, np.float32)}

    def step(cmd):
        nonlocal t
        assert cmd == t+1
        t += 1
        return state(), 0., False, t == len(before), {"success": False}

    actor = Actor()
    skipped = []
    def ordinary(obs, _):
        skipped.append(t)
        return collect.camera_observation(obs, {cam: np.zeros((96, 128, 3), np.uint8) for cam in actor.required_cameras})

    sampled = SimpleNamespace(task="sort", policy=actor, env=SimpleNamespace(unwrapped=scene), physics=[], noise=.003,
                              pads=dict.fromkeys(TASKS["sort"].arms, ()), observation=ordinary,
                              reset=lambda seed: (case, SimpleNamespace(step=step), state(), {"success": False}))
    monkeypatch.setattr(collect, "contacting_pads", lambda *_: 0)
    out = collect.collect_deployed(sampled, collect.Labels(sampled), 101, local_stride=4, transit_stride=10)
    assert prepared == list(range(len(before))) and skipped == [4]
    assert out["roll_in"] == "deployed" and out["episode_steps"] == len(before)
    np.testing.assert_array_equal(out["step"], [0, 1, 2, 3, 5, 6])
    np.testing.assert_array_equal(out["phase"], [-1, 3, 9, 9, 3, -3])
    np.testing.assert_array_equal(out["q"][:, 0, 0], out["step"])
    np.testing.assert_array_equal(out["terminal_frame"], [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(out["retries_by_arm"], [[0, 0], [0, 0], [0, 1], [0, 1], [0, 1], [0, 1]])
    assert json.loads(out["physical_case"])["actuator_seed"] == 17
    assert json.loads(out["stage_feedback"])["sort_grasp"]["right"]["retries"] == 1


def test_deployed_receipt_pins_actor_bundle_and_effective_feedback(tmp_path):
    from embodied_project.policy.artifacts import digest
    from embodied_project.strategies.metric_contact import policy

    bundle = tmp_path / "vision.json"
    bundle.write_text("{}")
    actor_path = tmp_path / "sort.pt"
    nominal_sha = "a"*64
    policy.save_actor(actor_path, policy.LocalActor(), task="sort", vision=bundle.name,
                      vision_sha256=digest(bundle), stage="metric_physical_bc", planner_sha256=nominal_sha)
    args = SimpleNamespace(task="sort", actor=actor_path, initial_only=False, feedback=["verify_sort_grasp"])
    _, meta, receipt = collect.deployment(tmp_path, args, nominal_sha)
    assert receipt["bundle"] == "vision.json" and receipt["bundle_sha256"] == digest(bundle)
    assert receipt["actor_sha256"] == digest(actor_path) and receipt["actor_stage"] == "metric_physical_bc"
    assert receipt["feedback"] == meta["feedback"] == {"verify_sort_grasp": True}
    assert {"sort_grasp", "sort_control"} <= receipt["controller_sources"].keys()
    args.feedback = []
    _, _, baseline = collect.deployment(tmp_path, args, nominal_sha)
    assert baseline["feedback"] == {} and "sort_grasp" not in baseline["controller_sources"]
    bundle.write_text("changed")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        collect.deployment(tmp_path, args, nominal_sha)
