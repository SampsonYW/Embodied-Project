"""Paired native-camera occlusions on fixed course layouts; these are static stress frames."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.perception.camera_model import front_sensor_map
from embodied_project.policy.artifacts import digest
from embodied_project.sim.camera_effects import apply_mounts, radial_warp
from embodied_project.sim.labels import VISIBILITY_SCHEMA
from embodied_project.sim.scenarios import make_environment
from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.control.simulation import sample_case
from embodied_project.strategies.grasp_vision.collect import SPLITS, reserve_scenes, shard_path, write_shard
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.workspace import PROJECT_ROOT
from .front_visibility import LABEL_RULE, evidence
from .vision_collect import FORMAT, Labels, scene_arrays


ROLL_IN = "paired_front_occlusion"
PHASE = -5


def evidence_name(visible, area):
    hidden, partial, _ = evidence(visible, area)
    return "hidden" if hidden else "partial" if partial else "clear"


def aim_joint_pose(model, seed, point, target, opening):
    """Find a joint-limited posture that places a point on the real gripper on the camera ray."""
    def world(q):
        pose = model.gripper(q)
        return pose[:3, 3] + pose[:3, :3] @ point
    q = np.array(seed, dtype=float, copy=True)
    q[5] = opening
    for _ in range(45):
        p = world(q)
        error = target-p
        if np.linalg.norm(error) < .002:
            return q
        jac = np.column_stack([(world(q+d)-p)/.001 for d in np.eye(6)[:5]*.001])
        change = jac.T @ np.linalg.solve(jac @ jac.T + .008**2*np.eye(3), error)
        q[:5] += change/max(1., np.max(np.abs(change))/.22)
        q = np.clip(q, *model.limits)
    return None


def ray_basis(eye, center, rng):
    ray = (eye-center)/np.linalg.norm(eye-center)
    x = np.cross(ray, [0., 1., 0.])
    x /= np.linalg.norm(x)
    angle = rng.uniform(-np.pi, np.pi)
    return ray, x*np.cos(angle) + np.cross(ray,x)*np.sin(angle)


def prop_builder(scene, rng):
    import sapien
    builder = scene.create_actor_builder()
    shape = str(rng.choice(["box", "capsule", "sphere"]))
    radius = rng.uniform(.024, .038)
    material = sapien.render.RenderMaterial()
    base = rng.uniform(.08, .75, 3) if rng.random() < .55 else np.full(3, rng.uniform(.12, .7))
    material.base_color = [*base, 1.]
    material.roughness = rng.uniform(.25, .95)
    material.metallic = rng.uniform(0., .5)
    elongation = rng.uniform(1., 1.75)
    if shape == "box":
        builder.add_box_visual(half_size=[radius, radius*elongation, radius*.8], material=material)
    elif shape == "capsule":
        builder.add_capsule_visual(radius=radius, half_length=radius*(elongation-.5), material=material)
    else:
        builder.add_sphere_visual(radius=radius, material=material)
    prop = builder.build_kinematic(name="front_camera_occluder")
    spec = dict(shape=shape, radius_m=radius, elongation=elongation, rgb=base.tolist(),
                roughness=material.roughness, metallic=material.metallic)
    return prop, spec


def apparent_prop_area(sim, case, prop):
    # The synchronized front-camera exposure is still in the renderer, even after reading the wrist camera.
    native = sim.cameras["front"].get_picture("Segmentation")[..., 1] == prop.per_scene_id
    mask = native.astype(np.uint8)
    h, w = mask.shape
    if sim.sim_config.front_camera_fov_y_deg is None:
        mask = cv2.remap(mask, front_sensor_map(w,h), None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    mask = radial_warp(mask, case.optics.get("front", {}).get("radial_k1", 0.), cv2.INTER_NEAREST)
    return float(cv2.resize(mask.astype(np.float32), IMAGE_HW[::-1], interpolation=cv2.INTER_AREA).sum())


def sweep_prop(at, ray, side, reference, target):
    at(np.zeros(3), "prop_center")
    perpendicular = np.cross(ray, side)
    found = False
    for clearance in (.095, .065, .13):
        for direction in (side, -side, perpendicular, -perpendicular):
            control = at(direction * clearance, "prop_side_candidate")
            unchanged = (control["target_evidence"] == "clear" and control["prop_front_area_px"] >= 1.
                         and abs(control["front_area_px"][target]-reference["front_area_px"][target]) < .05
                         and np.array_equal(control["front_mask_bits"][target], reference["front_mask_bits"][target]))
            if unchanged:
                control["occlusion_variant"] = "prop_side_control"
                found = True
                break
        if found:
            break
    # Locate a true sub-eight-pixel edge in this scene with the native renderer.
    lo, hi = 0., clearance
    for _ in range(10):
        mid = (lo+hi)/2
        row = at(direction * mid, "prop_edge")
        if row["target_evidence"] == "partial":
            break
        if row["target_evidence"] == "hidden":
            lo = mid
        else:
            hi = mid
    return found


class ScenePairs:
    def __init__(self, sampler, labels, case, seed):
        self.sim, self.labels, self.case = sampler.env.unwrapped, labels, case
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 7039]))
        self.rows, self.report = [], {}
        self.home = {a: r.get_qpos().copy() for a, r in self.sim.robots.items()}
        self.poses = np.stack([c.get_pose().to_transformation_matrix() for c in labels.cubes])
        self.eye = np.asarray(self.sim.cameras["front"].get_global_pose().p)

    def frame(self, index, source, variant, arm=None, prop=None):
        step = len(self.rows)
        state = {"joint_position": self.sim._joint_position()[0]}
        row, _ = self.labels.capture(self.case, state, step, PHASE, step, arm, False, read_contacts=False)
        if not np.array_equal(row["cube_world_pose_m"], self.poses):
            raise ValueError("A cube moved across fixed-layout occlusion exposures")
        area = row["front_area_px"][index]
        status = evidence_name(row["front_visible"][index],area)
        if variant == "reference":
            self.reference = area
        row.update(occlusion_target=np.int8(index), occlusion_pair_id=np.int8(index), occlusion_source=source,
                   occlusion_variant=variant, occlusion_arm=np.int8(ARM_INDEX.get(arm,-1)), target_evidence=status,
                   physics_step=np.int32(0), reference_area_px=self.reference,
                   prop_present=np.uint8(prop is not None),
                   prop_front_area_px=np.float32(apparent_prop_area(self.sim,self.case,prop) if prop else 0.),
                   occluder_pose_m=prop.get_pose().to_transformation_matrix() if prop else np.eye(4,dtype=np.float32))
        self.rows.append(row)
        return row

    def natural(self, index, arm, center, ray, side):
        import sapien
        robot, model = self.sim.robots[arm], kinematics(arm)
        link_bodies = [link.entity.find_component_by_type(sapien.render.RenderBodyComponent)
                       for link in robot.articulation.links if link.name not in ("base_link", "shoulder_link")]
        other_boxes = [body.get_global_aabb_fast() for other, bot in self.sim.robots.items() if other != arm
                       for link in bot.articulation.links
                       if (body := link.entity.find_component_by_type(sapien.render.RenderBodyComponent)) is not None]
        for transform in self.poses:
            extent = np.abs(transform[:3,:3]).sum(1)*self.sim.task_config.cube_half_size_m
            other_boxes.append(np.stack([transform[:3,3]-extent,transform[:3,3]+extent]))
        reached = 0
        for depth in self.rng.uniform(.095,.175,2):
            local = np.array([-.006, .0, self.rng.uniform(-.052,-.015)])
            opening = self.rng.uniform(.12, .95)
            guess = self.home[arm].copy()
            for shift in (0., -.014, .014, -.030, .030):
                q = aim_joint_pose(model, guess, local, center + ray*depth + side*shift, opening)
                if q is None:
                    continue
                guess = q
                robot.restore_qpos(q)
                self.sim.scene.update_render()
                boxes = [b.get_global_aabb_fast() for b in link_bodies if b is not None]
                if any(box[0,2] < .001 or any(np.all(box[1] >= other[0]) and np.all(other[1] >= box[0])
                                              for other in other_boxes) for box in boxes):
                    continue
                self.frame(index,"robot","robot_pose",arm=arm)
                reached += 1
        robot.restore_qpos(self.home[arm])
        return reached

    def target(self, index):
        import sapien
        center = self.poses[index,:3,3]
        color = self.labels.colors[index]
        arm = "left" if color == "green" and "left" in self.home else "right"
        ray, side = ray_basis(self.eye,center,self.rng)
        beginning = len(self.rows)
        reference = self.frame(index,"reference","reference")
        self.natural(index,arm,center,ray,side)
        prop, spec = prop_builder(self.sim.scene,self.rng)
        source = "prop_" + spec["shape"]
        direction = self.rng.normal(size=4)
        direction /= np.linalg.norm(direction)
        origin = center + ray*np.linalg.norm(self.eye-center)*self.rng.uniform(.25,.58)
        def at(displacement, variant):
            prop.set_pose(sapien.Pose(origin+displacement,direction))
            return self.frame(index,source,variant,prop=prop)
        try:
            side_control = sweep_prop(at,ray,side,reference,index)
        finally:
            self.sim.scene.remove_entity(prop)
        revealed = self.frame(index,"revealed","revealed")
        if (not np.array_equal(reference["front_mask_bits"],revealed["front_mask_bits"])
                or not np.array_equal(reference["q"],revealed["q"])):
            raise ValueError("Restoring the arm and removing the prop did not reproduce the reference")
        rows = self.rows[beginning:]
        by_source = {s:dict(Counter(r["target_evidence"] for r in rows if r["occlusion_source"] == s))
                     for s in ("reference","robot",source,"revealed")}
        self.report[color] = dict(by_source=by_source, natural_missing=sorted({"clear","partial","hidden"}-by_source["robot"].keys()),
                                  has_prop_side_control=bool(side_control), prop=spec,
                                  complete=(bool(side_control) and reference["target_evidence"]=="clear"
                                            and {r["target_evidence"] for r in rows}=={"hidden","partial","clear"}))


def run(args):
    if args.first < 0 or args.count < 1:
        raise ValueError("Use a nonnegative layout seed and positive count")
    out = (args.root/args.output).resolve()
    recipe = json.dumps(dict(format=FORMAT, task=args.task, roll_in=ROLL_IN, visibility_schema=VISIBILITY_SCHEMA,
                             code_sha256=digest(__file__), evidence=LABEL_RULE, strength="seed % 3"),
                        sort_keys=True)
    seeds = range(args.first,args.first+args.count)
    reserve_scenes(out,seeds,args.split,recipe)
    todo = []
    for seed in seeds:
        path = shard_path(out,args.split,seed)
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                if f["recipe"].item()!=recipe or f["split"].item()!=args.split or not np.all(f["seed"]==seed):
                    raise ValueError(f"Wrong existing acquisition at {path}")
        else:
            todo.append(seed)
    if not todo:
        return
    with make_environment(args.task,cameras=True,on_demand=True,reserve_rotation=True) as env:
        sim = env.unwrapped
        sampler = SimpleNamespace(env=env,task=args.task)
        labels = Labels(sampler)
        mounts = {k:c.local_pose for k,c in sim.cameras.items()}
        for seed in todo:
            case = sample_case(args.task,np.random.default_rng(seed),(0.,.55,1.)[seed%3])
            sim.task_config = replace(sim.task_config,**case.scene)
            env.reset(seed=seed)
            for camera,pose in mounts.items():
                sim.cameras[camera].local_pose=pose
            apply_mounts(env,case.mounts)
            labels.begin_scene()
            pairs = ScenePairs(sampler,labels,case,seed)
            for index in pairs.rng.permutation(len(labels.colors)):
                pairs.target(int(index))
            arrays = scene_arrays(labels,seed,pairs.rows,ROLL_IN,0,-1,False,False)
            arrays.update(format=FORMAT,task=args.task,split=args.split,recipe=recipe,contacts_valid=np.bool_(False),
                          occlusion_report=json.dumps(pairs.report,sort_keys=True))
            write_shard(shard_path(out,args.split,seed),arrays,args.compress)
            print(json.dumps(dict(seed=seed,split=args.split,frames=len(pairs.rows),targets=pairs.report)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--task",choices=("lift","stack","sort"),required=True)
    p.add_argument("--split",choices=SPLITS,required=True)
    p.add_argument("--first",type=int,required=True)
    p.add_argument("--count",type=int,required=True)
    p.add_argument("--compress",action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
