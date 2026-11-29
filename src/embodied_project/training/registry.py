"""Register a trainer without choosing a model, optimizer, framework or compute device."""
from dataclasses import dataclass, field
from typing import Callable

from embodied_project.plugins import discover, parameters
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT


@dataclass(frozen=True)
class TrainerSpec:
    id: str
    label: str
    run: Callable
    inputs: tuple = ()
    schema: dict = field(default_factory=dict)
    tasks: tuple = tuple(TASKS)
    reporting: dict = field(default_factory=dict)


def trainers(root=PROJECT_ROOT):
    return discover("trainers", TrainerSpec, root=root)


def configure(recipe, root=PROJECT_ROOT):
    if not isinstance(recipe, dict) or recipe.keys() - {"trainer", "task", "dataset", "seed", "parameters"}:
        raise ValueError("Invalid training recipe fields")
    spec = trainers(root).get(recipe.get("trainer"))
    if spec is None:
        raise ValueError("Register the selected trainer in configs/plugins.yaml or as a package entry point")
    task = recipe.get("task")
    if task not in spec.tasks or task not in TASKS:
        raise ValueError(f"Unsupported training task {task}")
    seed = recipe.get("seed", spec.reporting.get("default_seed", 0))
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a non-negative integer")
    result = {"trainer": spec.id, "task": task, "seed": seed,
              "parameters": parameters(spec.schema, recipe.get("parameters", {}))}
    if "dataset" in spec.inputs:
        dataset = recipe.get("dataset")
        if not isinstance(dataset, str) or not dataset or not (root / dataset).exists():
            raise ValueError("Choose an existing dataset or collected trajectory")
        result["dataset"] = dataset
    return result, spec
