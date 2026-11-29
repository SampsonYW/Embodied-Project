"""Verify recorded front masks against the labelled 3-D cube and the camera that exposed it."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from embodied_project.perception.camera_model import front_camera_matrix, front_render_intrinsics, front_sensor_map
from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.sim.camera_effects import mount_offset
from embodied_project.sim.settings import SimulationConfig
from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.control.simulation import sample_case
from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.workspace import write_json
from .front_supervision import audited_paths


def camera_rays(case):
    """Ray through each network pixel centre, undoing resampling, residual warp and course optics."""
    camera = SimulationConfig()
    w, h = camera.image_width, camera.image_height
    rows, cols = IMAGE_HW
    y, x = np.indices((rows, cols), dtype=np.float32)
    u, v = (x+.5)*w/cols-.5, (y+.5)*h/rows-.5
    du, dv = u-(w-1)/2, v-(h-1)/2
    k1 = case.optics.get("front", {}).get("radial_k1", 0.)
    warp = k1*(du*du+dv*dv)/(max(w, h)/2)**2
    native = cv2.remap(front_sensor_map(w, h), u+du*warp, v+dv*warp, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    fx, fy, cx, cy = front_render_intrinsics(w, h)
    local = np.stack((np.ones_like(x), -(native[:, :, 0]-cx)/fx, -(native[:, :, 1]-cy)/fy), axis=-1)
    pose = front_camera_matrix() @ mount_offset(case.mounts.get("front", {})).to_transformation_matrix()
    rays = local @ pose[:3, :3].T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return pose, rays


def box_mask(origin, rays, pose):
    """Intersect every optical ray with the posed solid cube; no renderer labels enter this test."""
    rel = (origin-pose[:3, 3]) @ pose[:3, :3]
    direction = rays @ pose[:3, :3]
    safe = np.where(np.abs(direction)>1e-12, direction, np.copysign(1e-12, direction))
    a, b = (-CUBE_HALF_SIZE_M-rel)/safe, (CUBE_HALF_SIZE_M-rel)/safe
    return np.minimum(a, b).max(axis=-1).clip(min=0) <= np.maximum(a, b).min(axis=-1)


def sample_world_centres(shard):
    q = shard["q"][:, 0]
    configurations, inverse = np.unique(q, axis=0, return_inverse=True)
    arm = kinematics(shard["arms"].tolist()[0])
    transforms = np.stack([arm.gripper(joints) for joints in configurations])[inverse]
    offset = shard["wrist_rel"][:, 0] + pad_midpoint_in_gripper(q[:, 5])[:, None, :]
    return transforms[:, None, :3, 3] + np.einsum("nij,ncj->nci", transforms[:, :3, :3], offset)


def inspect(path):
    with np.load(path, allow_pickle=False) as shard:
        task, seed = shard["task"].item(), int(shard["seed"][0])
        strengths = shard["strength"]
        if not len(strengths) or not np.all(strengths == strengths[0]):
            raise ValueError(f"Inconsistent camera perturbation within {path}")
        case = sample_case(task, np.random.default_rng(seed), float(strengths[0]))
        camera_pose, rays = camera_rays(case)
        origin = camera_pose[:3, 3]
        if "front_camera_world_pose_m" in shard:
            camera = SimulationConfig()
            if (not np.allclose(shard["front_camera_world_pose_m"], camera_pose, rtol=0, atol=2e-6)
                    or not (shard["front_raw_hw"] == [camera.image_height,camera.image_width]).all()
                    or not np.allclose(shard["front_radial_k1"], case.optics.get("front", {}).get("radial_k1", 0.))):
                raise ValueError(f"Saved camera and calibration reconstructed from seed {seed} differ")
        world = sample_world_centres(shard)
        xy = shard["front_xy"]
        xy_difference = np.linalg.norm(world[:, :, :2]-xy, axis=-1)*1000
        # Both labels describe the same physical centre. Allow 0.1 mm for numeric differences in FK.
        if not np.all(xy_difference <= 0.1):
            raise ValueError(f"Tabletop XY and wrist-derived world centre differ in {path}")
        # Test the stored XY at independently reconstructed height as well as the inter-camera agreement.
        world[:, :, :2] = xy
        masks = np.unpackbits(shard["front_mask_bits"], axis=-1, count=IMAGE_HW[1]).astype(bool)
        i, c, y, x = np.nonzero(masks)
        vectors = world[i, c]-origin
        directions = rays[y, x]
        depth = np.sum(vectors*directions, axis=1)
        miss = np.linalg.norm(vectors-depth[:, None]*directions, axis=1)
        # A visible sample lies on a cube face, at most half a body diagonal from its centre.
        outside = (miss > np.sqrt(3)*CUBE_HALF_SIZE_M) | (depth <= 0)
        # Each stored mask pixel represents an area average. Accept a neighbouring ray at silhouette edges.
        bad_ids = np.flatnonzero(outside)
        if len(bad_ids):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    neighbour = rays[(y[bad_ids]+dy).clip(0, IMAGE_HW[0]-1),
                                     (x[bad_ids]+dx).clip(0, IMAGE_HW[1]-1)]
                    along = np.sum(vectors[bad_ids]*neighbour, axis=1)
                    gap = np.linalg.norm(vectors[bad_ids]-along[:, None]*neighbour, axis=1)
                    outside[bad_ids] &= (gap > np.sqrt(3)*CUBE_HALF_SIZE_M) | (along <= 0)
        pixels = shard["front"][i, :, y, x].astype(np.int16)
        margin = (pixels[:, 0]-pixels[:, 1])*np.where(c == 0, 1, -1)
        area = shard["front_area_px"]
        clear = (area>=8)&masks.any((-1, -2))
        query = shard["planner_query"].astype(bool) | (shard["phase"] == -1)
        counts = Counter(layouts=1, frames=len(world), target_observations=int(area.size),
                         clear=int(clear.sum()), hidden=int((area==0).sum()), clear_queries=int((clear & query[:, None]).sum()),
                         visible_mask_pixels=int(len(i)), outside_cube_pixels=int(outside.sum()),
                         pixels_with_expected_rgb_order=int((margin>0).sum()))
        ref_iou, ref_centre, shifted_iou = [], [], []
        if "cube_world_pose_m" in shard:
            all_poses = shard["cube_world_pose_m"]
            if not np.allclose(all_poses[..., :2, 3], xy, atol=1e-6, rtol=0):
                raise ValueError(f"Stored scene poses and supervised XY differ at {path}")
            if "occlusion_variant" in shard:
                targets, variants = shard["occlusion_target"], shard["occlusion_variant"]
                references = [(j, int(targets[j])) for j in np.flatnonzero(variants=="reference")]
            else:
                references = [(j, c) for j in np.flatnonzero(shard["phase"]==-1) for c in range(xy.shape[1])]
            for index, color in references:
                pose = all_poses[index, color]
                truth = masks[index, color]
                ideal = box_mask(origin, rays, pose)
                wrong = pose.copy()
                wrong[1, 3] += .050
                shifted = box_mask(origin, rays, wrong)
                if truth.any() and ideal.any():
                    ref_iou.append(float((truth & ideal).sum()/(truth | ideal).sum()))
                    ref_centre.append(float(np.linalg.norm(np.argwhere(truth).mean(0)-np.argwhere(ideal).mean(0))))
                    shifted_iou.append(float((truth & shifted).sum()/max(1, (truth | shifted).sum())))
        bad = [{"step": int(shard["step"][i[j]]), "color": shard["colors"].tolist()[int(c[j])],
                "pixel_xy": [int(x[j]), int(y[j])]} for j in np.flatnonzero(outside)[:2]]
        return task, seed, counts, xy_difference.flatten(), ref_iou, ref_centre, shifted_iou, bad


def run(receipts, destination, splits=("training", "validation")):
    reports = {}
    seeds = set()
    for split in splits:
        groups, offsets, ious, centres, controls, bad = {}, [], [], [], [], []
        for path in audited_paths(receipts, split):
            task, seed, cnt, err, iou, center, shifted, misses = inspect(path)
            if seed in seeds:
                raise ValueError(f"Repeated audit layout {seed}")
            seeds.add(seed)
            groups.setdefault(task, Counter()).update(cnt)
            offsets.extend(err)
            ious.extend(iou)
            centres.extend(center)
            controls.extend(shifted)
            bad.extend(dict(task=task, seed=seed, **m) for m in misses)
        def quantiles(values):
            return dict(count=len(values), median=float(np.median(values)), p90=float(np.percentile(values, 90)),
                        maximum=float(np.max(values))) if len(values) else dict(count=0)
        reports[split] = dict(by_task=groups, fk_xy_difference_mm=quantiles(offsets),
                              reference_mask_iou=quantiles(ious), reference_centroid_delta_px=quantiles(centres),
                              reference_iou_with_50mm_y_shift=quantiles(controls), outside_examples=bad[:20])
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, reports)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", nargs="+", choices=("training", "validation", "blind"),
                        default=("training", "validation"), help="Dataset partitions to audit")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.audit, args.output, args.split)
