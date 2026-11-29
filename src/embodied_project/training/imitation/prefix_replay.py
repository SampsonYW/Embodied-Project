"""Compare physical state and commanded actions at the grasp-to-placement transition."""


import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.observations import camera_observation
from embodied_project.sim.camera_effects import image_observation


RIGHT = ARM_INDEX["right"]


def observation(sampler, state, case, cameras):
    images = sampler.env.unwrapped.capture_images(cameras) if cameras else {}
    return image_observation(camera_observation(state, images), case.optics)


def branch_snapshot(sim, state):
    return dict(q=np.array(state["joint_position"][RIGHT]).tolist(),
                poses=[cube.get_pose().to_transformation_matrix().tolist() for cube in (sim.red_cube,sim.green_cube)],
                velocities=[np.r_[b.linear_velocity,b.angular_velocity].tolist() for b in (sim.red_body,sim.green_body)])


def compare_prefix(reference, candidate):
    ref, other = reference["commands"], candidate["commands"]
    if len(ref)!=len(other) or (reference["snapshot"] is None)!=(candidate["snapshot"] is None):
        return {"matched":False,"reason":"different command count or only one reached phase 6"}
    cmds = float(np.max(np.abs(np.asarray(ref)-np.asarray(other)))) if len(ref) else 0.
    answer = dict(command_max_rad=cmds, matched=cmds<=2e-5)
    if reference["snapshot"] is not None:
        a,b = reference["snapshot"],candidate["snapshot"]
        qerr = float(np.max(np.abs(np.asarray(a["q"])-b["q"])))
        poses = np.asarray(a["poses"])-b["poses"]
        pos = float(np.max(np.linalg.norm(poses[:,:3,3],axis=1))*1000)
        rot = float(np.abs(poses[:,:3,:3]).max())
        vd = np.abs(np.asarray(a["velocities"])-b["velocities"])
        answer.update(q_max_rad=qerr, cube_position_max_mm=pos, rotation_matrix_max=rot,
                      linear_velocity_max_m_s=float(vd[:,:3].max()), angular_velocity_max_rad_s=float(vd[:,3:].max()),
                      matched=bool(answer["matched"] and qerr<=2e-4 and pos<=.1 and rot<=.002 and
                                   vd[:,:3].max()<=.002 and vd[:,3:].max()<=.02))
    return answer
