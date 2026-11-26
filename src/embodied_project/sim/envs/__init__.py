"""Tabletop scenes available through Gymnasium."""
import gymnasium as gym

from embodied_project.tasks import TASKS
from .lift import LiftEnv
from .sort import SortEnv
from .stack import StackEnv
from .tower import TowerEnv


SCENES = {scene.task_id: scene for scene in (LiftEnv, StackEnv, SortEnv, TowerEnv)}


def register_envs():
    for name, scene in SCENES.items():
        gym.register(id=TASKS[name].gym_id, entry_point=scene)
