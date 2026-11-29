"""Declarative entry points. Discovery does not initialize a renderer or learning framework."""
from hashlib import sha256

from embodied_project.policy import PolicySpec
from embodied_project.perception.estimators import estimator_spec

from .settings import TASKS, DEFAULT_ESTIMATOR, ESTIMATOR_OPTION
from .reporting import GEOMETRY_REPORT, RESIDUAL_REPORT


def model_path(task, options, root):
    return root / (options.get("artifact") or f"configs/policies/{task}.json")


def pin_artifact(task, options, root):
    p = model_path(task, options, root)
    if not p.is_file():
        raise ValueError(f"No trained model for {task} at {p}")
    digest = sha256(p.read_bytes()).hexdigest()
    if options.get("sha256") and options["sha256"] != digest:
        raise ValueError("Model digest differs from the saved run")
    return {**options, "artifact": options.get("artifact") or p.relative_to(root).as_posix(), "sha256": digest}


def build_geometry(context, options):
    from .policy import make_policy
    from .residual import Residual
    model = Residual(estimator=options.get("estimator", DEFAULT_ESTIMATOR))
    return make_policy(context.task, model, estimator_spec(model.estimator, context.root).build())


def build_residual(context, options):
    from .policy import make_policy
    from .residual import Residual
    p = model_path(context.task, options, context.root)
    pin_artifact(context.task, options, context.root)
    model = Residual.load(p, context.task)
    return make_policy(context.task, model, estimator_spec(options.get("estimator", model.estimator), context.root).build())


def vision_components(task, options, root):
    from .residual import Residual
    name = options.get("estimator")
    if not name and "artifact" in options:
        name = Residual.load(model_path(task, options, root), task).estimator
    spec = estimator_spec(name or DEFAULT_ESTIMATOR, root)
    return [{"id": spec.id, "role": "视觉估计", "label": spec.label or spec.id,
             "description": spec.description, "diagnostics": spec.diagnostics}]


def camera_mode(options):
    return "camera"


geometry = PolicySpec("tabletop_geometry", "视觉几何控制", build_geometry, TASKS,
                      {"estimator": ESTIMATOR_OPTION}, input_mode=camera_mode, on_demand=True, reporting=GEOMETRY_REPORT, components=vision_components)
residual = PolicySpec("tabletop_residual", "视觉与残差策略", build_residual, TASKS, {
    "estimator": ESTIMATOR_OPTION,
    "artifact": {"label": "模型路径（留空使用入选模型）", "type": "string"},
    "sha256": {"label": "模型 SHA-256（复测时核对）", "type": "string"},
}, input_mode=camera_mode, resolve=pin_artifact, on_demand=True, reporting=RESIDUAL_REPORT, components=vision_components)
