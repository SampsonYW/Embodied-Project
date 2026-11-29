"""Collect synchronized Lift camera supervision along a frozen deployed policy."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from time import monotonic

import cv2
import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX, DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.policy.artifacts import digest
from embodied_project.policy.observations import camera_observation
from embodied_project.sim.camera_effects import image_observation, radial_warp
from embodied_project.sim.labels import cube_labels, input_mask
from embodied_project.strategies.control.contract import IMAGE_HW, rgb_views
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.neural_contact import local_policy
from embodied_project.strategies.neural_contact.sampler import EpisodeSampler, contacting_pads
from embodied_project.workspace import PROJECT_ROOT


FORMAT = "lift_grasp_rgb_supervision_v1"
SPLITS = ("training", "validation", "blind")
CAMERAS = ("front", "right_wrist")


def shard_path(output, split, seed):
    return output / split / f"scene-{seed:010d}.npz"


def reserve_scenes(output, seeds, split, recipe):
    """Atomically reserve scene identities across all processes and all splits."""
    (output / split).mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output / "scenes.sqlite3", timeout=60)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS scenes "
                   "(seed INTEGER PRIMARY KEY, split TEXT NOT NULL, recipe TEXT NOT NULL)")
        for seed in seeds:
            row = db.execute("SELECT split, recipe FROM scenes WHERE seed = ?", (seed,)).fetchone()
            if row is not None and row != (split, recipe):
                raise ValueError(f"Scene {seed} already belongs to {row[0]} with a different split or recipe")
            if row is None:
                for other in SPLITS:
                    if other != split and shard_path(output, other, seed).exists():
                        raise ValueError(f"Scene {seed} already has a shard in {other}")
                db.execute("INSERT INTO scenes VALUES (?, ?, ?)", (seed, split, recipe))


def red_mask(env, camera, optics):
    """Red foreground on the input pixel grid, after native-sensor and case warps."""
    labels = cube_labels(env, camera)
    labels = radial_warp(labels, optics.get(camera, {}).get("radial_k1", 0.), cv2.INTER_NEAREST)
    return input_mask(labels, "red", IMAGE_HW)


def frame_labels(sampler, case, state, exposed, step, phase, phase_tick):
    """All poses, q, segmentation and images refer to the same pre-command state."""
    sim = sampler.env.unwrapped
    rgb = rgb_views(CAMERAS, exposed["images"])
    # LiftEnv supplies the effective landmarks in each finger's own URDF frame.
    pads = []
    rotation = None
    for link, local_point in sim._pads:
        pose = link.entity_pose.to_transformation_matrix()
        pads.append((pose @ local_point)[:3])
        if link.name == "gripper_link":
            rotation = pose[:3, :3]
    if len(pads) != 2 or rotation is None:
        raise ValueError("Lift requires two pad landmarks and the fixed gripper_link frame")
    pad_mid = np.mean(pads, axis=0)
    cube = np.asarray(sim.red_cube.get_pose().p, dtype=np.float32)
    relative = (cube - pad_mid) @ rotation  # world row-vector to fixed gripper coordinates
    row = dict(front=rgb[0], wrist=rgb[1], q=np.asarray(state["joint_position"][ARM_INDEX["right"]],
               dtype=np.float32).copy(), front_xy=cube[:2].copy(), wrist_rel=relative.astype(np.float32),
               step=np.int32(step), phase=np.int8(phase), phase_tick=np.int32(phase_tick),
               jaw_width_m=np.float32(np.linalg.norm(pads[1] - pads[0])),
               contacts=np.uint8(contacting_pads(sim, sim.red_cube, sampler.pads["right"])),
               cube_world=cube.copy(), pad_mid_world=np.asarray(pad_mid, dtype=np.float32),
               gripper_rotation=np.asarray(rotation, dtype=np.float32))
    for camera, key in zip(CAMERAS, ("front", "wrist"), strict=True):
        mask, area = red_mask(sampler.env, camera, case.optics)
        row["visible" if key == "wrist" else "front_visible"] = np.uint8(mask.any())
        row[key + "_red_pixels"] = np.int32(mask.sum())
        row[key + "_red_area_px"] = area
        row[key + "_mask_bits"] = np.packbits(mask, axis=-1)
    return row


def sample_tick(phase, tick, length, contact_stride, context_stride):
    if phase in (-1, 4):
        return tick == 0
    stride = contact_stride if phase in (1, 2) else context_stride
    return tick % stride == 0 or tick == length - 1


@torch.inference_mode()
def collect_scene(sampler, seed, *, initial_only=False, contact_stride=1, context_stride=6):
    case, physics, state, metrics = sampler.reset(seed)
    rows = []
    step = hold_tick = 0
    terminal = truncated = False
    while True:
        motion = sampler.policy.planner.motion_phase
        if motion is None:
            phase, tick, length = (-1, 0, 1) if step == 0 else (4, hold_tick, 0)
            if step:
                hold_tick += 1
        else:
            _, phase, tick, length = motion
        if sample_tick(phase, tick, length, contact_stride, context_stride):
            # Render each camera once. Get the segmentation from that same exposure.
            images = sampler.env.unwrapped.capture_images(CAMERAS)
            exposed = image_observation(camera_observation(state, images), case.optics)
            rows.append(frame_labels(sampler, case, state, exposed, step, phase, tick))
            if initial_only:
                break
            # The auxiliary camera exposure never provides extra inputs to the frozen actor.
            needed = {name: exposed["images"][name] for name in sampler.policy.required_cameras}
            observation = camera_observation(state, needed)
        else:
            observation = sampler.observation(state, case)
        command = sampler.policy.act(observation)
        state, _, terminal, truncated, metrics = physics.step(command)
        step += 1
        if terminal or truncated:
            break
    arrays = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    arrays.update(seed=np.full(len(rows), seed, dtype=np.int64),
                  strength=np.full(len(rows), (0., .55, 1.)[seed % 3], dtype=np.float32),
                  episode_success=np.full(len(rows), -1 if initial_only else int(metrics["success"]), dtype=np.int8),
                  episode_steps=np.int32(step), terminated=np.bool_(terminal), truncated=np.bool_(truncated))
    return arrays


def write_shard(path, arrays, compress):
    # A killed collector can leave an isolated .tmp file. Readers only glob complete .npz shards.
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            save = np.savez_compressed if compress else np.savez
            save(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def already_collected(path, seed, split, recipe):
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as shard:
        if (str(shard["format"].item()) != FORMAT or str(shard["split"].item()) != split
                or str(shard["recipe"].item()) != recipe or not np.all(shard["seed"] == seed)
                or not len(shard["seed"])):
            raise ValueError(f"Existing scene has incompatible provenance: {path}")
    return True


def run(args):
    if args.first < 0 or args.count < 1 or args.first + args.count - 1 > np.iinfo(np.int64).max:
        raise ValueError("Expected a positive scene count and nonnegative signed 64-bit seeds")
    if min(args.contact_stride, args.context_stride) < 1:
        raise ValueError("Frame strides must be positive")
    root = args.root.resolve()
    actor_path, output = root / args.actor, root / args.output
    fingerprint = digest(actor_path)
    mode = "initial_only" if args.initial_only else "trajectory"
    selection = dict(format=FORMAT, actor_sha256=fingerprint, acquisition=mode)
    if not args.initial_only:
        selection.update(contact_stride=args.contact_stride, context_stride=args.context_stride)
    recipe = json.dumps(selection, sort_keys=True)
    seeds = range(args.first, args.first + args.count)
    reserve_scenes(output, seeds, args.split, recipe)
    todo = [seed for seed in seeds if not already_collected(shard_path(output, args.split, seed), seed, args.split, recipe)]
    print(json.dumps(dict(split=args.split, mode=mode, requested=len(seeds), skipped=len(seeds)-len(todo),
                          pending=len(todo), actor_sha256=fingerprint)), flush=True)
    if not todo:
        return
    device = select_device(args.device)
    actor, meta = local_policy.load_actor(actor_path, task="lift", device="cpu")
    if digest(actor_path) != fingerprint:
        raise ValueError("The actor changed while being loaded; supply a frozen checkpoint")
    planner_sha = digest(root / "configs/policies/lift.json")
    if meta.get("planner_sha256") and meta["planner_sha256"] != planner_sha:
        raise ValueError("The Lift coarse planner differs from the frozen actor's planner")
    sampler = EpisodeSampler(root, meta, device, gamma=.99, noise=DEFAULT_ACTION_NOISE_STD_RAD,
                             shaping_weight=0., stop_file=None)
    try:
        sampler.actor.load_state_dict(actor.state_dict())
        started = monotonic()
        frames = 0
        for i, seed in enumerate(todo, start=1):
            arrays = collect_scene(sampler, seed, initial_only=args.initial_only,
                                   contact_stride=args.contact_stride, context_stride=args.context_stride)
            arrays.update(format=FORMAT, split=args.split, acquisition=mode, actor_sha256=fingerprint,
                          vision_sha256=meta["vision_sha256"], planner_sha256=planner_sha, recipe=recipe,
                          camera_stride=np.int32(meta["camera_stride"]),
                          action_noise_std_rad=np.float32(DEFAULT_ACTION_NOISE_STD_RAD))
            write_shard(shard_path(output, args.split, seed), arrays, args.compress)
            frames += len(arrays["seed"])
            elapsed = monotonic() - started
            print(json.dumps(dict(split=args.split, seed=seed, scenes_written=i, rows=len(arrays["seed"]),
                                  success=int(arrays["episode_success"][0]), physical_steps=int(arrays["episode_steps"]),
                                  seconds_per_scene=round(elapsed / i, 3), frames_per_second=round(frames / elapsed, 2))),
                  flush=True)
    finally:
        sampler.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--actor", type=Path, required=True, help="Frozen local-residual Lift actor checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--first", type=int, required=True, help="First physical layout seed, inclusive")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--initial-only", action="store_true", help="One independent reset and exposure per scene")
    parser.add_argument("--contact-stride", type=int, default=1, help="Save every Nth descent/closure tick")
    parser.add_argument("--context-stride", type=int, default=6, help="Save every Nth approach/lift tick")
    parser.add_argument("--compress", action="store_true", help="Compress complete scene shards on disk")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
