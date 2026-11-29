"""Physical contact and carried-object checks for simulated demonstrations."""

import numpy as np

from embodied_project.policy.observations import camera_observation
from embodied_project.sim.actuation import JointActuator
from embodied_project.sim.camera_effects import apply_mounts, image_observation
from embodied_project.sim.scenarios import make_environment
from embodied_project.tasks import TASKS
from embodied_project.sim.training_episode import sample_case
from embodied_project.training.imitation.task_return import shaped_return


HANDOFF_M = .05
HANDOFF_FRAMES = 3
PAD_LINKS = {"gripper_link", "moving_jaw_so101_v1_link"}


def contacting_pads(sim, cube, pads):
    touched = set()
    for contact in sim.scene.get_contacts():
        a, b = (body.entity for body in contact.bodies)
        other = b if a == cube else a if b == cube else None
        if other in pads and any(np.linalg.norm(point.impulse) > 1e-8 for point in contact.points):
            touched.add(other)
    return len(touched)


def grasp_contact(sim, cube, fingers):
    return contacting_pads(sim, cube, fingers) > 0


def trial(task, policy, seed, noise, stopped=lambda: False, *, record_partial=False, on_reset=None, handoff_pads=1):
    import sapien
    rng = np.random.default_rng(seed)
    strength = (0., .55, 1.)[seed % 3]
    case = sample_case(task, rng, strength)
    actuator = JointActuator(TASKS[task].arms, case.actuator_seed, noise)
    with make_environment(task, cameras=True, on_demand=True, scene=case.scene) as env:
        sim = env.unwrapped
        cubes = [sim.red_cube] if task == "lift" else [sim.red_cube, sim.green_cube]
        for cube in cubes:
            body = cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            scale = rng.uniform(1-.2*strength, 1+.2*strength)
            body.mass, body.inertia = body.mass*scale, body.inertia*scale
            material = body.collision_shapes[0].physical_material
            friction = rng.uniform(1-.25*strength, 1+.25*strength)
            material.static_friction, material.dynamic_friction = friction, .85*friction
        obs, _ = env.reset(seed=seed)
        apply_mounts(env, case.mounts)
        if on_reset is not None:
            on_reset(sim)
        green_start = np.array(sim.green_cube.get_pose().p[:2], copy=True) if task == "stack" else None
        peak = 0.
        handoff = {}
        held = {}
        streak = dict.fromkeys(TASKS[task].arms, 0)
        pads = {arm: {link.entity for link in robot.articulation.links if link.name in PAD_LINKS}
                for arm, robot in sim.robots.items()}
        placement = {}
        for step in range(1, sim.max_episode_steps+1):
            if step % 16 == 1 and stopped():
                return {"seed": int(seed), "steps": step-1, "partial": True} if record_partial else None
            cameras = policy.required_cameras
            images = sim.capture_images(cameras) if cameras else {}
            reading = image_observation(camera_observation(obs, images), case.optics)
            phase = getattr(getattr(policy, "planner", None), "motion_phase", None)
            obs, _, done, limit, info = env.step(actuator(policy(reading)))
            phase = getattr(policy, "last_motion_phase", phase)
            for arm in getattr(policy, "last_restarted_arms", ()):
                streak[arm] = 0
                handoff.pop(arm, None)
                held.pop(arm, None)
                placement.pop(arm, None)
            m = info["task_metrics"]
            if task == "lift":
                peak = max(peak, m["cube_bottom_height_m"])
            elif task == "stack":
                peak = max(peak, m["red_position_m"][2] - sim.task_config.cube_half_size_m)
            if phase and phase[1] == 3:
                arm = phase[0]
                cube = sim.red_cube if arm == "right" else sim.green_cube
                transform = cube.get_pose().to_transformation_matrix()
                height = float(transform[2, 3] - sim.task_config.cube_half_size_m * abs(transform[2, :3]).sum())
                touching = height >= HANDOFF_M and contacting_pads(sim, cube, pads[arm]) >= handoff_pads
                streak[arm] = streak[arm]+1 if touching else 0
                if phase[2] == phase[3]-1 or done or limit:
                    handoff[arm] = height
                    held[arm] = streak[arm] >= HANDOFF_FRAMES
            if phase and phase[1]==5 and phase[2]==phase[3]-1:
                arm = phase[0]
                if task=="stack":
                    vertical_gap = m["red_position_m"][2]-m["green_position_m"][2]-2*sim.task_config.cube_half_size_m
                    placement[arm] = dict(offset_m=float(m["center_offset_m"]),height_gap_m=float(vertical_gap),
                                          supported=bool(m["stack_supported"]),before_release=True)
                if task=="sort":
                    color = "red" if arm=="right" else "green"
                    xy = m[color+"_position_m"][:2]
                    bounds = np.asarray(getattr(sim.task_config,color+"_target")).reshape(2,2)
                    # Distance to the valid target rectangle, in metres.
                    outside = np.maximum(np.maximum(bounds[:,0]-xy,xy-bounds[:,1]),0.)
                    placement[arm] = dict(offset_m=float(np.linalg.norm(xy-bounds.mean(axis=1))),
                                          outside_target_m=float(np.linalg.norm(outside)),before_release=True)
            if done or limit or policy.diagnostics.get("control_failure"):
                success = bool(m["success"])
                physical = {"peak_m": float(peak)} if task in ("lift", "stack") else {}
                if task == "stack":
                    physical.update(supported=bool(m["stack_supported"]), center_offset_m=float(m["center_offset_m"]))
                    red, green = np.asarray(m["red_position_m"]), np.asarray(m["green_position_m"])
                    physical["stack_terminal"] = dict(
                        xy_error_m=(red[:2]-green[:2]).tolist(),
                        height_gap_m=float(red[2]-green[2]-2*sim.task_config.cube_half_size_m),
                        green_drift_m=float(np.linalg.norm(green[:2]-green_start)),
                        stable=bool(m["stable"]), released=not m["robot_contact"], hold_steps=int(m["success_streak"]))
                if task == "sort":
                    physical.update(red_in_target=bool(m["red_in_target"]), green_in_target=bool(m["green_in_target"]))
                return {"seed":int(seed), "steps":step, "success":success, "handoff_m":handoff,
                        "handoff_held":held, "placement_sample":placement,
                        "return":float(shaped_return(task, success, m, peak)), **physical, **policy.diagnostics}
    raise RuntimeError("Simulator exceeded its task horizon")
