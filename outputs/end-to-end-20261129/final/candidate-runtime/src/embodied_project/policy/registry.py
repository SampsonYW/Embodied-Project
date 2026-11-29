"""Algorithm-independent inference boundary. Only trusted local packages supply factories."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from embodied_project.plugins import discover, parameters
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT


class Policy(Protocol):
    def __call__(self, observation): ...


@dataclass(frozen=True)
class PolicyContext:
    task: str
    cube_pose: Callable | None = None
    seed: int | None = None
    root: Path = PROJECT_ROOT


@dataclass(frozen=True)
class PolicySpec:
    id: str
    label: str
    build: Callable
    tasks: tuple = tuple(TASKS)
    schema: dict = field(default_factory=dict)
    input_mode: Callable = lambda options: "state"
    resolve: Callable = lambda task, options, root: dict(options)
    on_demand: bool = False
    reporting: dict = field(default_factory=dict)
    components: Callable | None = None

    def configure(self, task, options, root=PROJECT_ROOT):
        if task not in self.tasks:
            raise ValueError(f"{self.id} does not support {task}")
        return self.resolve(task, parameters(self.schema, options), root)


def policies(root=PROJECT_ROOT):
    from embodied_project.controllers.providers import builtin_policies
    return discover("policies", PolicySpec, builtin_policies(), root)
