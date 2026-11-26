"""Adapt a selected tabletop model to the course SDK using measured device calibration."""
import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.data.adapters import JointCalibration
from embodied_project.policy.course import CoursePolicy
from embodied_project.policy.observations import camera_observation
from embodied_project.perception.estimators import estimator_spec
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT
from .policy import make_policy
from .residual import Residual


class DevicePredictor:
    def __init__(self, layout, policy, calibration):
        self.rows = [ARM_INDEX[a] for a in layout.arms]
        self.task = layout.task
        self.policy = policy
        self.calibration = calibration

    def reset(self):
        self.policy.reset()

    def __call__(self, inputs):
        measured = np.zeros((2, 6), dtype=np.float32)
        measured[self.rows] = self.calibration.to_radians(inputs["state"]).reshape(-1, 6)
        state = {"joint_position": measured, "task_id": self.task, "prompt": inputs["prompt"]}
        images = {name: inputs["images"][name] for name in self.policy.required_cameras}
        command = self.policy(camera_observation(state, images))
        return self.calibration.from_radians(command[self.rows].reshape(-1))


def course_policy(task, *, weights, calibration, root=PROJECT_ROOT):
    layout = TASKS[task]
    model = Residual.load(weights, task)
    controller = make_policy(task, model, estimator_spec(model.estimator, root).build())
    adapter = DevicePredictor(layout, controller, JointCalibration.from_file(calibration, layout))
    return CoursePolicy(layout, adapter)
