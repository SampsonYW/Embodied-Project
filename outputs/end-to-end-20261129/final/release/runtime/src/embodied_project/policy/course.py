"""Course deployment bridge for a predictor in verified real-device joint units."""
import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.data.adapters import course_input
from .observations import camera_observation


class DevicePredictor:
    """Run a radian joint policy against calibrated course measurements and camera names."""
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


class CoursePolicy:
    def __init__(self, layout, predictor):
        self.layout = layout
        self.predictor = predictor

    def reset(self, **kwargs):
        reset = getattr(self.predictor, "reset", None)
        if reset is not None:
            reset()

    def get_action(self, observation):
        inputs = course_input(self.layout, observation)
        actions = np.asarray(self.predictor(inputs), dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if (actions.ndim != 2 or not len(actions) or actions.shape[1] != len(self.layout.joint_fields)
                or not np.isfinite(actions).all()):
            raise ValueError("Expected a finite [horizon, active joints] absolute target sequence")
        return actions

    get_actions = get_action
