"""Adapt a selected tabletop model to the course SDK using measured device calibration."""
from embodied_project.data.adapters import JointCalibration
from embodied_project.policy.course import CoursePolicy, DevicePredictor
from embodied_project.perception.estimators import estimator_spec
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT
from .policy import make_policy
from .residual import Residual


def course_policy(task, *, weights, calibration, root=PROJECT_ROOT):
    layout = TASKS[task]
    model = Residual.load(weights, task)
    controller = make_policy(task, model, estimator_spec(model.estimator, root).build())
    adapter = DevicePredictor(layout, controller, JointCalibration.from_file(calibration, layout))
    return CoursePolicy(layout, adapter)
