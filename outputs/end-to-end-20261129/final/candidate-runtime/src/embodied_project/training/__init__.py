"""Declarative plugin interface for offline and online learners."""
from .registry import TrainerSpec, trainers

__all__ = ["TrainerSpec", "TrainingContext", "run_training", "trainers"]


def __getattr__(name):
    if name in {"TrainingContext", "run_training"}:
        from . import runner
        return getattr(runner, name)
    raise AttributeError(name)
