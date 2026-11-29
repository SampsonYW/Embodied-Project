"""Discover explicitly installed local extensions and validate their declared parameters."""
from importlib import import_module
from importlib.metadata import entry_points
from collections.abc import Mapping
import math
from pathlib import Path

import yaml

from .workspace import PROJECT_ROOT


class _Providers(Mapping):
    def __init__(self, group, expected_type, loaders):
        self.group = group
        self.expected_type = expected_type
        self.loaders = loaders
        self.loaded = {}

    def __iter__(self):
        return iter(self.loaders)

    def __len__(self):
        return len(self.loaders)

    def __contains__(self, key):
        return key in self.loaders

    def __getitem__(self, key):
        if key not in self.loaded:
            item = self.loaders[key]()
            if not isinstance(item, self.expected_type) or item.id != key:
                raise ValueError(f"Invalid {self.group} provider: {key}")
            self.loaded[key] = item
        return self.loaded[key]


def discover(group, expected_type, builtins=(), root=PROJECT_ROOT):
    loaders = {item.id: (lambda item=item: item) for item in builtins}
    providers = [(ep.name, ep.load) for ep in entry_points(group=f"embodied_project.{group}")]
    path = Path(root) / "configs" / "plugins.yaml"
    if path.is_file():
        local = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key, target in (local.get(group) or {}).items():
            module, separator, name = target.partition(":")
            if not separator or not name.isidentifier():
                raise ValueError(f"Invalid {group} provider: {target}")
            providers.append((key, lambda m=module, n=name: getattr(import_module(m), n)))
    for key, load in providers:
        if key in loaders:
            raise ValueError(f"Duplicate {group} provider: {key}")
        loaders[key] = load
    return _Providers(group, expected_type, loaders)


def describe(spec):
    """JSON data owned by the producer, serializable without its executable code."""
    return {**spec.reporting, "id": spec.id, "label": spec.label, "tasks": list(spec.tasks),
            "parameters": spec.schema, "inputs": list(getattr(spec, "inputs", ()))}


def parameters(schema, supplied):
    if not isinstance(supplied, dict) or supplied.keys() - schema.keys():
        raise ValueError(f"Expected parameters from {list(schema)}")
    result = {}
    for key, field in schema.items():
        value = supplied.get(key, field.get("default"))
        if value is None:
            if field.get("required"):
                raise ValueError(f"Missing parameter {key}")
            continue
        kind = field.get("type", "string")
        valid = {"integer": type(value) is int, "number": type(value) in (int, float),
                 "boolean": type(value) is bool, "string": isinstance(value, str),
                 "object": isinstance(value, dict)}.get(kind, False)
        if not valid or (field.get("choices") and value not in field["choices"]):
            raise ValueError(f"Invalid {key}: {value!r}")
        if kind in ("number", "integer") and (not math.isfinite(value) or
                value < field.get("min", -math.inf) or value > field.get("max", math.inf)):
            raise ValueError(f"Parameter {key} outside its range")
        result[key] = value
    return result


def provider_metadata(identifier, factory):
    """Identify the concrete implementation used by this run, including local modules."""
    from hashlib import sha256
    import inspect
    from importlib.metadata import PackageNotFoundError, version

    module = inspect.getmodule(factory)
    name = module.__name__ if module else type(factory).__module__
    result = {"id": identifier, "module": name, "callable": getattr(factory, "__qualname__", type(factory).__name__)}
    file = getattr(module, "__file__", None)
    if file and Path(file).is_file():
        result["module_sha256"] = sha256(Path(file).read_bytes()).hexdigest()
    try:
        result["package_version"] = version(name.split(".")[0])
    except PackageNotFoundError:
        pass
    return result
