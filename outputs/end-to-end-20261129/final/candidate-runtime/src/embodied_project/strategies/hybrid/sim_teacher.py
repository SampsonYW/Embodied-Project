"""Privileged contact teacher used only while collecting simulation demonstrations."""
import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.strategies.tabletop.geometry import cell_center, kinematics
from embodied_project.strategies.tabletop.policy import TOOLS
from embodied_project.strategies.tabletop.prior import PAD
from .policy import LIMITS_RAD
from .rollouts import HANDOFF_M


ALIGNMENT_METHOD = "independent_cartesian_contact_v1"
FINGERS = ("gripper_link", "moving_jaw_so101_v1_link")


def translated_command(arm, nominal, local_point, displacement):
    """Move a point on the commanded wrist pose, preserving its orientation and joint bounds."""
    result = np.array(nominal, copy=True)
    shift = np.asarray(displacement, dtype=float)
    length = np.linalg.norm(shift)
    if length < 1e-7:
        return result
    shift = shift * min(1., .015 / length)
    model = kinematics(arm)
    pose = model.gripper(nominal)
    point = pose[:3, 3] + pose[:3, :3] @ local_point
    jac = np.empty((3, 5))
    angular = np.empty_like(jac)
    for j in range(5):
        q = np.array(nominal, dtype=float, copy=True)
        q[j] += .001
        other = model.gripper(q)
        jac[:, j] = (other[:3, 3] + other[:3, :3] @ local_point - point) / .001
        skew = other[:3, :3] @ pose[:3, :3].T
        angular[:, j] = np.array([skew[2, 1] - skew[1, 2], skew[0, 2] - skew[2, 0],
                                  skew[1, 0] - skew[0, 1]]) / .002
    # Orientation changes cost 4 cm/rad; damping also limits ill-conditioned poses.
    normal = jac.T @ jac + .04**2 * angular.T @ angular + .01**2 * np.eye(5)
    change = np.linalg.solve(normal, jac.T @ shift)
    change /= max(1., np.max(np.abs(change) / LIMITS_RAD[:5]))
    result[:5] = np.clip(result[:5] + change, model.limits[0, :5], model.limits[1, :5])
    return result


class CartesianTeacher:
    """The RGB policy supplies the deployed nominal and features. Only this collector reads physics."""

    def __init__(self, actor, task, *, teach_pick, teach_place):
        self.actor = actor
        self.planner = actor.planner
        self.task = task
        self.teach_pick = teach_pick
        self.teach_place = teach_place
        self.records = []
        self.picked = set()
        self.pick_shift = {}
        self.held_offset = {}
        self.place_shift = {}
        self.last_place_command = {}
        self.actor.observe_action = self.capture
        self.captured = None

    def bind(self, sim):
        self.sim = sim
        self.fingers = {arm: {link for link in robot.articulation.links if link.name in FINGERS}
                        for arm, robot in sim.robots.items()}
        if any(len(links) != 2 for links in self.fingers.values()):
            raise ValueError("Simulation teacher requires both SO-101 finger links")

    @property
    def required_cameras(self):
        return self.actor.required_cameras

    @property
    def diagnostics(self):
        return self.actor.diagnostics

    def capture(self, arm, phase, x, nominal, command):
        self.captured = (arm, phase, x, nominal)

    def touching(self, arm, cube):
        touched = set()
        for contact in self.sim.scene.get_contacts():
            a, b = contact.bodies
            other = b if a.entity == cube else a if b.entity == cube else None
            if other in self.fingers[arm] and any(np.linalg.norm(p.impulse) > 1e-8 for p in contact.points):
                touched.add(other)
        return len(touched)

    def __call__(self, obs):
        self.captured = None
        command = self.actor(obs)
        if self.captured is None:
            return command
        arm, phase, x, nominal = self.captured
        row = ARM_INDEX[arm]
        color = "red" if arm == "right" else "green"
        cube = getattr(self.sim, color + "_cube")
        pose = cube.get_pose().to_transformation_matrix()
        position = pose[:3, 3]
        bottom = position[2] - self.sim.task_config.cube_half_size_m * np.abs(pose[2, :3]).sum()
        fingers = self.touching(arm, cube) if phase >= 3 else 0
        if phase == 3 and fingers == 2 and bottom >= HANDOFF_M:
            self.picked.add(arm)
        if phase in (1, 2, 3) and self.teach_pick:
            # Correct the RGB localization error at the deployed planner's original grasp.
            # Freeze it before contact: a moving held cube is not a new pick target.
            if arm not in self.pick_shift:
                estimate = np.asarray(self.diagnostics[color + "_xy_m"])
                self.pick_shift[arm] = np.r_[position[:2] - estimate, 0.]
            point = PAD if self.task == "stack" else np.asarray(TOOLS[self.task][int(phase == 3)])
            target = translated_command(arm, nominal, point, self.pick_shift[arm])
        elif phase in (5, 6) and self.teach_place and arm in self.picked:
            measured = kinematics(arm).gripper(obs["joint_position"][row])
            if fingers == 2:
                self.held_offset[arm] = measured[:3, :3].T @ (position - measured[:3, 3])
            if arm not in self.held_offset:
                return command
            # Re-use the last measured attachment through release. Reconstructing it after
            # the cube has detached would turn a dropped cube into a fictitious carried one.
            local = self.held_offset[arm]
            if self.task == "stack":
                goal = np.asarray(self.sim.green_cube.get_pose().p)[:2]
            else:
                goal = cell_center(getattr(self.sim.task_config, color + "_target"))
            if fingers == 2:
                # Add only the new change in command to the observed held cube. The
                # loaded wrist can lag its commanded position by several centimetres.
                model = kinematics(arm)
                planned = model.gripper(nominal)
                previous = model.gripper(self.last_place_command.get(arm, nominal))
                motion = planned[:3, 3] - previous[:3, 3] + (planned[:3, :3] - previous[:3, :3]) @ local
                self.place_shift[arm] = np.r_[goal - position[:2] - motion[:2], 0.]
            elif arm not in self.place_shift:
                # A cube can slip after the pickup attachment was measured and before
                # a two-pad placement observation supplied the first correction.
                return command
            target = translated_command(arm, nominal, local, self.place_shift[arm])
            if self.task == "stack" and phase == 6 and fingers == 2:
                # Defer opening while both fingers still hold an off-centre cube.
                if np.linalg.norm(position[:2] - goal) > self.sim.task_config.center_tolerance_m:
                    target[-1] = np.clip(self.planner.start[-1], nominal[-1] - LIMITS_RAD[-1], nominal[-1])
        else:
            return command
        command[row] = np.clip(target, self.actor.contract.lower, self.actor.contract.upper)
        if phase in (5, 6):
            self.last_place_command[arm] = command[row].copy()
        self.records.append((arm, phase, x, command[row] - nominal))
        return command
