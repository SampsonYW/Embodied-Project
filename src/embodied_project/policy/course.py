"""Course deployment bridge for a predictor in verified real-device joint units."""
import numpy as np

from embodied_project.data.adapters import course_input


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
