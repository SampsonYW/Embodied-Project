"""Collect synchronized, task-native multi-view metric labels in simulation."""
import argparse
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX, DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.perception.estimators import PlanarPose
from embodied_project.artifacts import digest
from embodied_project.policy.observations import camera_observation
from embodied_project.sim.camera_effects import image_observation, radial_warp
from embodied_project.sim.labels import VISIBILITY_SCHEMA, cube_instances, cube_labels, input_mask
from embodied_project.policy.contract import IMAGE_HW, rgb_views
from embodied_project.policy.recurrent import select_device
from embodied_project.training.vision.collect_lift import SPLITS, reserve_scenes, shard_path, write_shard
import embodied_project.policy.local.contact as local_policy
from embodied_project.training.rollout import EpisodeSampler, MotionClock, contacting_pads, finished
from embodied_project.perception.detector.features import OBJECTS
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT
from embodied_project.controllers.gripper_geometry import PAD_POINTS


FORMAT = "metric_contact_rgb_supervision_v1"
LOCAL_PHASES = (1, 2, 5, 6)
class ScenePoseRollIn:
    """Training data acquisition only: visit loaded placement configurations."""
    cameras = ()

    def __init__(self, sim):
        self.sim = sim

    def estimate(self, observation, objects, diagnostics):
        result = {}
        for color in objects:
            pose = getattr(self.sim, color + "_cube").get_pose().to_transformation_matrix()
            yaw = (np.arctan2(pose[1, 0], pose[0, 0]) + np.pi/4) % (np.pi/2) - np.pi/4
            xy = pose[:2, 3].copy()
            diagnostics[color + "_xy_m"] = xy.tolist()
            diagnostics[color + "_heading_deg"] = float(np.rad2deg(yaw))
            result[color] = PlanarPose(xy, float(yaw))
        return result


def visible_masks(env, camera, optics, instances, rgb_hw):
    labels = cube_labels(env, camera, instances=instances)
    if labels.shape != rgb_hw:
        raise ValueError(f"{camera} instance buffer and RGB exposure dimensions differ")
    labels = radial_warp(labels, optics.get(camera, {}).get("radial_k1", 0.), cv2.INTER_NEAREST)
    masks, areas = zip(*(input_mask(labels, color, IMAGE_HW) for color, _, _ in instances), strict=True)
    return np.stack(masks), np.asarray(areas, dtype=np.float32)


def pad_geometry(links):
    poses = {k: v.entity_pose.to_transformation_matrix() for k, v in links.items()}
    pads = np.stack([(poses[name] @ point)[:3] for name, point in PAD_POINTS.items()])
    return pads.mean(0), poses["gripper_link"][:3, :3], np.linalg.norm(pads[0] - pads[1])


class Labels:
    def __init__(self, sampler):
        self.sampler = sampler
        self.sim = sampler.env.unwrapped
        self.arms = TASKS[sampler.task].arms
        self.cameras = TASKS[sampler.task].cameras
        self.colors = ("red",) if sampler.task == "lift" else OBJECTS
        self.pads = {}
        for arm in self.arms:
            links = self.sim.robots[arm].articulation.links
            self.pads[arm] = {link.name: link for link in links if link.name in PAD_POINTS}
            if set(self.pads[arm]) != PAD_POINTS.keys():
                raise ValueError(f"Missing SO-101 finger landmarks on the {arm} arm")

    def begin_scene(self):
        self.instances = cube_instances(self.sim, self.colors)
        self.cubes = [getattr(self.sim, color + "_cube") for color, _, _ in self.instances]

    def capture(self, case, state, step, phase, tick, arm, query, *, read_contacts=True):
        images = self.sim.capture_images(self.cameras)
        observation = image_observation(camera_observation(state, images), case.optics)
        rgb = rgb_views(self.cameras, observation["images"])
        masks, area = zip(*(visible_masks(self.sampler.env, cam, case.optics, self.instances, images[cam].shape[:2])
                            for cam in self.cameras), strict=True)
        vis = [mask.any(axis=(1, 2)).astype(np.uint8) for mask in masks]
        poses = np.stack([c.get_pose().to_transformation_matrix() for c in self.cubes])
        positions = poses[:, :3, 3].astype(np.float32)
        bottom = positions[:, 2] - self.sim.task_config.cube_half_size_m * np.abs(poses[:, 2, :3]).sum(1)
        relative, widths, touched, rotations = [], [], [], []
        for name in self.arms:
            midpoint, rotation, width = pad_geometry(self.pads[name])
            relative.append((positions - midpoint) @ rotation)
            rotations.append(rotation)
            widths.append(width)
            if read_contacts:
                touched.append([contacting_pads(self.sim, cube, self.sampler.pads[name]) for cube in self.cubes])
        row = dict(front=rgb[0], wrist=rgb[1:], q=state["joint_position"][[ARM_INDEX[a] for a in self.arms]].copy(),
                   front_xy=positions[:, :2].copy(), wrist_rel=np.asarray(relative, np.float32),
                   cube_world_pose_m=poses,
                   front_camera_world_pose_m=self.sim.cameras["front"].get_global_pose().to_transformation_matrix(),
                   front_raw_hw=np.asarray(images["front"].shape[:2], dtype=np.int32),
                   front_radial_k1=np.float32(case.optics.get("front", {}).get("radial_k1", 0.)),
                   front_visible=vis[0], visible=np.stack(vis[1:]), front_area_px=area[0],
                   front_mask_bits=np.packbits(masks[0], axis=-1, bitorder="big"),
                   wrist_area_px=np.stack(area[1:]), jaw_width_m=np.asarray(widths, np.float32),
                   cube_bottom_m=bottom.astype(np.float32),
                   gripper_rotation=np.asarray(rotations, np.float32), step=np.int32(step), phase=np.int8(phase),
                   phase_tick=np.int16(tick), active_arm=np.int8(ARM_INDEX.get(arm, -1)),
                   planner_query=np.uint8(query))
        if read_contacts:
            row["contacts"] = np.asarray(touched, np.uint8)
        return row, observation


@torch.inference_mode()
def collect_scene(sampler, labels, seed, *, use_actor, roll_in, initial_only, local_stride, transit_stride):
    case, physics, state, metrics = sampler.reset(seed)
    labels.begin_scene()
    planner = sampler.policy.planner
    original = planner.estimator
    actor = sampler.policy if use_actor else planner
    if roll_in == "guided":
        planner.estimator = ScenePoseRollIn(sampler.env.unwrapped)
    rows = []
    step = 0
    terminal = truncated = False
    try:
        while True:
            motion = planner.motion_phase
            query = bool(planner.needs_image)
            if step == 0:
                arm, phase, tick, length = None, -1, 0, 1
            elif motion:
                arm, phase, tick, length = motion
            elif query:
                arm, phase, tick, length = ("left" if sampler.task == "sort" else "right"), -2, 0, 1
            else:
                arm, phase, tick, length = None, 9, 0, 0
            stride = local_stride if phase in LOCAL_PHASES else transit_stride
            sample = step == 0 or query or (motion and (tick % stride == 0 or tick + 1 == length))
            if sample:
                row, obs = labels.capture(case, state, step, phase, tick, arm, query)
                rows.append(row)
                if initial_only:
                    break
            else:
                cameras = actor.required_cameras
                images = labels.sim.capture_images(cameras) if cameras else {}
                obs = image_observation(camera_observation(state, images), case.optics)
            command = actor(obs)
            state, _, terminal, truncated, metrics = physics.step(command)
            step += 1
            if terminal or truncated:
                if not finished(planner) and planner.motion_phase:
                    arm = planner.motion_phase[0]
                row, _ = labels.capture(case, state, step, 9, 0, arm, False)
                rows.append(row)
                break
    finally:
        planner.estimator = original
    return scene_arrays(labels, seed, rows, roll_in, step, -1 if initial_only else int(metrics["success"]),
                        terminal, truncated)


def scene_arrays(labels, seed, rows, roll_in, step, success, terminal, truncated):
    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    arrays.update(seed=np.full(len(rows), seed, np.int64),
                  strength=np.full(len(rows), (0., .55, 1.)[seed % 3], np.float32),
                  episode_success=np.int8(success),
                  episode_steps=np.int32(step), roll_in=roll_in, terminated=np.bool_(terminal),
                  truncated=np.bool_(truncated), arms=list(labels.arms), colors=list(labels.colors),
                  cube_entity_ids=np.asarray([entity for _, entity, _ in labels.instances], dtype=np.int64),
                  cube_shape_ids=np.asarray([shape for _, _, shape in labels.instances], dtype=np.int64),
                  visibility_schema=VISIBILITY_SCHEMA)
    return arrays


def deployed_metadata(row, phase, clock, arms, *, terminal=False):
    arm, stage, tick = phase[:3] if phase else (None, -1, -1)
    row.update(executed_phase=np.int8(stage), executed_phase_tick=np.int16(tick),
               executed_arm=np.int8(ARM_INDEX.get(arm, -1)), terminal_frame=np.uint8(terminal),
               retries_by_arm=np.asarray([clock.retries.get(a, 0) for a in arms], dtype=np.int16))
    if not terminal and row["phase"] >= 0:
        row.update(phase=np.int8(stage if phase else -4), phase_tick=np.int16(tick),
                   active_arm=np.int8(ARM_INDEX.get(arm, -1)))


@torch.inference_mode()
def collect_deployed(sampler, labels, seed, *, local_stride, transit_stride):
    """Run the published actor through its normal RGB/q interface, recording pre-command frames."""
    case, physics, state, _ = sampler.reset(seed)
    labels.begin_scene()
    actor = sampler.policy
    clock = MotionClock(sampler.task)
    rows = []
    step = 0
    while True:
        planner = actor.planner
        motion = planner.motion_phase
        query = bool(planner.needs_image)
        arm, phase, tick, duration = motion if motion else (None, -4, 0, 0)
        if step == 0:
            phase = -1
        elif query and not motion:
            phase = -2
            arm = "left" if sampler.task == "sort" and planner.leg == 1 else "right"
        stride = local_stride if phase in LOCAL_PHASES else transit_stride
        # Every check/hold during lifting, and every physical recovery or parking command.
        capture = (step == 0 or query or phase in (3, 8, 9)
                   or (motion and (tick % stride == 0 or tick+1 == duration)))
        if capture:
            row, full = labels.capture(case, state, step, phase, tick, arm, query)
            obs = camera_observation(state, {cam: full["images"][cam] for cam in actor.required_cameras})
        else:
            obs = sampler.observation(state, case)
        clock.prepare(actor, obs)
        command = actor.act(obs)
        if capture:
            deployed_metadata(row, clock.phase, clock, labels.arms)
            rows.append(row)
        state, _, done, truncated, metrics = physics.step(command)
        step += 1
        if done or truncated:
            row, _ = labels.capture(case, state, step, -3, 0, None, False)
            deployed_metadata(row, None, clock, labels.arms, terminal=True)
            rows.append(row)
            break
    data = scene_arrays(labels, seed, rows, "deployed", step, int(metrics["success"]), done, truncated)
    from embodied_project.controllers.stage_feedback import diagnostics
    data.update(stage_feedback=json.dumps(diagnostics(actor), default=lambda v: np.asarray(v).tolist(), sort_keys=True),
                physical_case=json.dumps(dict(layout_seed=case.layout_seed, actuator_seed=case.actuator_seed,
                    scene=case.scene, mounts=case.mounts, optics=case.optics, action_noise_std_rad=sampler.noise,
                    bodies=[dict(mass_kg=body.mass, inertia_kg_m2=body.inertia,
                                 static_friction=body.collision_shapes[0].physical_material.static_friction,
                                 dynamic_friction=body.collision_shapes[0].physical_material.dynamic_friction)
                            for body, _, _ in sampler.physics]),
                    default=lambda v: np.asarray(v).tolist(), sort_keys=True))
    return data


def deployment(root, args, planner_sha):
    import embodied_project.controllers.stage_feedback as feedback
    import embodied_project.policy.contact.policy as policy
    import embodied_project.controllers.pickup_guard as sort_control
    import embodied_project.perception.grasp_observation as sort_grasp
    import embodied_project.controllers.tabletop.planner as tabletop

    if args.actor is None or args.initial_only or getattr(args, "detector", None) is not None:
        raise ValueError("Deployed acquisition requires --actor, complete episodes, and the actor's own vision bundle")
    actor_path = root / args.actor
    actor_sha = digest(actor_path)
    actor, meta = policy.load_actor(actor_path, task=args.task)
    if digest(actor_path) != actor_sha or meta["planner_sha256"] != planner_sha:
        raise ValueError("Deployed actor changed or its coarse planner fingerprint differs")
    bundle = policy.detector_path(root, meta, getattr(args, "bundle", None)).resolve()
    controls = feedback.control_fields(args.task, meta, getattr(args, "feedback", None),
                                       retry_monitor_sha256=getattr(args, "retry_monitor_sha256", None))
    meta = dict(meta, **controls, vision=str(bundle))
    if not controls.get("retry_monitor_sha256"):
        meta.pop("retry_monitor_sha256", None)
    sources = dict(policy=digest(policy.__file__), planner=digest(tabletop.__file__))
    if controls["feedback"].get("verify_sort_grasp"):
        sources.update(sort_grasp=digest(sort_grasp.__file__), sort_control=digest(sort_control.__file__))
    receipt = dict(actor_sha256=actor_sha, actor_stage=meta["stage"], actor_format=meta["format"],
                   bundle_sha256=meta["bundle_sha256"], camera_stride=meta["camera_stride"],
                   bundle=bundle.relative_to(root).as_posix() if bundle.is_relative_to(root) else str(bundle),
                   controller_sources=sources, action_noise_std_rad=DEFAULT_ACTION_NOISE_STD_RAD,
                   layout_seed="scene seed", strengths=[0., .55, 1.], strength_index="seed % 3",
                   capture="pre-command actor RGB; all lift, retry-open and park ticks", **controls)
    return actor, meta, receipt


def run(args):
    if min(args.count, args.local_stride, args.transit_stride) < 1 or args.first < 0:
        raise ValueError("Need positive scene count/strides and a nonnegative first seed")
    root, output = args.root.resolve(), (args.root / args.output).resolve()
    planner_sha = digest(root / "configs/policies" / (args.task + ".json"))
    actor = None
    if args.roll_in == "deployed":
        actor, metadata, inputs = deployment(root, args, planner_sha)
    else:
        if (args.detector is None or getattr(args, "bundle", None) is not None
                or getattr(args, "feedback", None) is not None or getattr(args, "retry_monitor_sha256", None)):
            raise ValueError("Nominal/guided acquisition requires --detector. Bundle and feedback select deployed actors.")
        detector = (root / args.detector).resolve()
        metadata = dict(format=local_policy.FORMAT, task=args.task, vision=str(detector), camera_stride=2)
        detector_sha = digest(detector)
        inputs = dict(detector_sha256=detector_sha, actor_sha256=digest(root / args.actor) if args.actor else None)
    recipe = json.dumps(dict(format=FORMAT, visibility_schema=VISIBILITY_SCHEMA, task=args.task, **inputs,
                        planner_sha256=planner_sha, initial_only=args.initial_only, roll_in=args.roll_in,
                        local_stride=args.local_stride, transit_stride=args.transit_stride), sort_keys=True)
    seeds = range(args.first, args.first + args.count)
    reserve_scenes(output, seeds, args.split, recipe)
    todo = []
    for seed in seeds:
        path = shard_path(output, args.split, seed)
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                if (str(old["recipe"].item()) != recipe or str(old["split"].item()) != args.split
                        or not np.all(old["seed"] == seed)):
                    raise ValueError(f"Existing metric vision shard does not match this acquisition: {path}")
        else:
            todo.append(seed)
    if not todo:
        return
    if args.actor and args.roll_in != "deployed":
        actor, metadata = local_policy.load_actor(root / args.actor, task=args.task, vision_sha256=detector_sha)
        if metadata.get("planner_sha256") and metadata["planner_sha256"] != planner_sha:
            raise ValueError("Roll-in actor coarse planner differs from the installed planner")
        metadata = dict(metadata, vision=str(detector))
    sampler = EpisodeSampler(root, metadata, select_device(args.device), gamma=.99,
                             noise=DEFAULT_ACTION_NOISE_STD_RAD, shaping_weight=0., stop_file=None)
    try:
        if actor is not None:
            sampler.actor.load_state_dict(actor.state_dict())
        labels = Labels(sampler)
        started = monotonic()
        for index, seed in enumerate(todo, start=1):
            roll = args.roll_in
            if roll == "mixed":
                roll = ("nominal", "guided")[(seed // 3) % 2]
            if roll == "deployed":
                arrays = collect_deployed(sampler, labels, seed, local_stride=args.local_stride,
                                          transit_stride=args.transit_stride)
            else:
                arrays = collect_scene(sampler, labels, seed, use_actor=actor is not None, roll_in=roll,
                                       initial_only=args.initial_only, local_stride=args.local_stride,
                                       transit_stride=args.transit_stride)
            arrays.update(task=args.task, format=FORMAT, split=args.split, recipe=recipe)
            write_shard(shard_path(output, args.split, seed), arrays, args.compress)
            print(json.dumps({"task": args.task, "split": args.split, "seed": seed, "scenes": index,
                              "frames": len(arrays["seed"]), "success": int(arrays["episode_success"]),
                              "roll_in": roll, "seconds_per_scene": (monotonic() - started) / index}), flush=True)
    finally:
        sampler.env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("lift", "stack", "sort"), required=True)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--detector", type=Path, help="Legacy three-color detector used by nominal/guided collection")
    p.add_argument("--actor", type=Path, help="Frozen local actor, or a published metric_contact actor in deployed mode")
    p.add_argument("--bundle", type=Path, help="Optional relocation of the deployed actor's fingerprinted visual bundle")
    from embodied_project.controllers.stage_feedback import cli as feedback_cli
    feedback_cli(p)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p.add_argument("--initial-only", action="store_true")
    p.add_argument("--local-stride", type=int, default=3)
    p.add_argument("--transit-stride", type=int, default=12)
    p.add_argument("--roll-in", choices=("mixed", "nominal", "guided", "deployed"), default="mixed")
    p.add_argument("--compress", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
