"""Fingerprint and copy the deployable asset graphs of frozen course policies."""

import json
import os
from pathlib import Path, PurePosixPath
from shutil import copyfile
from tempfile import NamedTemporaryFile

import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import feedback, policy as contact
from embodied_project.strategies.metric_contact.frozen_actor import freeze_actor
from embodied_project.strategies.metric_contact.vision import MetricSensor
from embodied_project.strategies.metric_stack import policy as stack
from embodied_project.strategies.metric_stack.sampler import prefix_feedback
from embodied_project.strategies.neural_contact.sac import actor_hash


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def portable(root, path):
    result = Path(os.path.abspath(path)).relative_to(Path(root).absolute())
    return result.as_posix()


def verified_copy(source, target, sha):
    """An existing immutable file is reusable. Publication never exposes a partial copy."""
    if target.is_file():
        require(digest(target) == sha, f"Changed frozen asset at {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        copyfile(source, temporary)
        require(digest(temporary) == sha, f"Asset changed while publishing {source}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def copy_manifest(source, target, files):
    for name, checksum in files.items():
        verified_copy(source / name, target / name, checksum)


def verify_files(root, files):
    for name, checksum in files.items():
        require(digest(root / name) == checksum, f"Frozen file checksum mismatch at {root / name}")


def candidate_assets(root, task, path, blocked):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    fine = payload.get("format") == stack.FORMAT
    module = stack if fine else contact
    actor, meta = module.load_actor(path, task=task, device="cpu")
    require(task == "stack" or not fine, "Only Stack supports a precision placement actor")
    files = {}

    def add(filename, expected=None):
        name = portable(root, filename)
        signature = digest(filename)
        require(expected is None or signature == expected, f"Deployment dependency changed at {filename}")
        files[name] = signature
        return name

    def locate(reference, checksum):
        candidates = [root / reference]
        parts = PurePosixPath(str(reference).replace("\\", "/")).parts
        for anchor in ("outputs", "configs", "assets"):
            if anchor in parts:
                candidates.append(root.joinpath(*parts[parts.index(anchor):]))
        for candidate in candidates:
            if (Path(os.path.abspath(candidate)).is_relative_to(root) and candidate.is_file()
                    and digest(candidate) == checksum):
                return Path(os.path.abspath(candidate))
        raise ValueError(f"Could not resolve pinned repository asset {reference}")

    def vision_graph(bundle, project, visited):
        key = (bundle.resolve(), project.resolve())
        if key in visited:
            return
        visited.add(key)
        data = read(bundle)
        add(bundle)
        model = data["checkpoint"]
        anchor = {"bundle": bundle.parent, "repo": project}[model["relative_to"]]
        add(anchor / model["path"], model["sha256"])
        if "front" in data:
            front = data["front"]
            add(bundle.parent / front["layout_ranges"], front["layout_ranges_sha256"])
            manifest = project / front["path"]
            add(manifest, front["sha256"])
            selected = read(manifest)
            entry = selected["tasks"][task]
            for member in entry.get("members", [entry]):
                add(manifest.parent / member["weights"], member["sha256"])
                if member.get("kind") == "calibrated":
                    base = manifest.parent / member["base_bundle"]
                    add(base, member["base_sha256"])
                    base_root = manifest.parent / selected["base_root"] if "base_root" in selected else project
                    vision_graph(base, base_root, visited)

    bindings = {}
    if fine:
        deps = {key: locate(meta[key], meta[key+"_sha256"]) if meta.get(key) else None
                for key in ("prefix", "vision", "alignment")}
        for key, file in deps.items():
            if file is not None:
                bindings[key] = add(file, meta[key + "_sha256"])
        _, coarse = contact.load_actor(deps["prefix"], task=task, vision_sha256=meta["vision_sha256"])
        bundle = deps["vision"]
        if deps["alignment"] is not None:
            alignment = torch.load(deps["alignment"], map_location="cpu", weights_only=True)
            for used in alignment["split_seeds"].values():
                require(blocked.isdisjoint(used), "A planned layout appears in alignment fitting")
    else:
        coarse, bundle = meta, locate(meta["vision"],meta["vision_sha256"])
        bindings.update(vision=portable(root,bundle),bundle=portable(root,bundle))
    add(root / f"configs/policies/{task}.json", coarse["planner_sha256"])
    vision_graph(bundle, root, set())
    sensor = MetricSensor(root, bundle, device="cpu")
    require(sensor.task == task and sensor.bundle_sha256 == meta["vision_sha256"], "Actor and visual sensor differ")
    for used in sensor.split_seeds.values():
        require(blocked.isdisjoint(used), "A planned layout was used to fit or validate vision")
    controls = feedback.control_fields(task, meta, precision=fine)
    return dict(controller="metric_stack" if fine else "metric_contact", source_sha256=digest(path),
                weights_sha256=actor_hash(actor), stage=meta["stage"], assets=files, controls=controls, bindings=bindings,
                vision=portable(root, bundle), planner_sha256=coarse["planner_sha256"],
                original_parent_sha256=meta.get("parent_sha256"),
                prefix_identity=[meta["prefix_sha256"], meta["vision_sha256"], coarse["planner_sha256"],
                                 prefix_feedback(controls["feedback"]), controls.get("retry_monitor_sha256")] if fine else None)


def freeze_candidate(root, runtime, task, label, spec, blocked):
    path = root / spec["actor"]
    record = candidate_assets(root, task, path, blocked)
    require(spec.get("sha256", record["source_sha256"]) == record["source_sha256"], f"Incorrect candidate SHA at {path}")
    copy_manifest(root, runtime, record["assets"])
    fine = record["controller"] == "metric_stack"
    _, meta = (stack if fine else contact).load_actor(path, task=task)
    controls = feedback.control_fields(task, meta, spec.get("feedback"), precision=fine,
                                       retry_monitor_sha256=spec.get("retry_monitor_sha256"))
    obj = dict(label=label, path=str(path), sha256=record["source_sha256"], stage=record["stage"],
               weights_sha256=record["weights_sha256"], artifact_feedback=record["controls"]["feedback"],
               retry_monitor_sha256=record["controls"].get("retry_monitor_sha256"))
    target = runtime / f"actors/{task}/{label}.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    freeze_actor(obj, target, controls["feedback"], controls.get("retry_monitor_sha256"))
    if any(meta[key] != value for key,value in record["bindings"].items()):
        data = torch.load(target,map_location="cpu",weights_only=True)
        data.update(record["bindings"])
        with target.open("wb") as stream:
            torch.save(data,stream)
    if fine:
        record["prefix_identity"][-2:] = [prefix_feedback(controls["feedback"]), controls.get("retry_monitor_sha256")]
    result = dict(record, id=label, task=task, source=portable(root, path), actor=portable(runtime, target),
                  sha256=digest(target), controls=controls)
    # Resolve again against the package. This catches a sidecar which only works on the training machine.
    frozen_actor, frozen_meta = (stack if fine else contact).load_actor(target, task=task)
    require(actor_hash(frozen_actor) == result["weights_sha256"] and frozen_meta["stage"] == result["stage"],
            "Relocating asset references changed the deployed actor")
    if fine:
        for key in ("prefix", "vision", "alignment"):
            stack.source_path(runtime, frozen_meta, key)
    else:
        resolved = contact.detector_path(runtime, frozen_meta)
        require(resolved.resolve().is_relative_to(runtime.resolve()), "Contact vision resolves outside the release")
    return result


def common_files(root):
    files = list((root / "assets/robots/so101").rglob("*"))
    files += [p for p in (root / "src/embodied_project").rglob("*") if p.suffix in {".py", ".json", ".yaml", ".yml"}]
    files += [root / "configs/plugins.yaml"]
    return {portable(root, p): digest(p) for p in sorted(files) if p.is_file()}


def deployed_policy(directory, task, calibration, device="cpu"):
    """Return the course get_action/reset interface backed by the frozen actor and its own assets."""
    from embodied_project.strategies.metric_contact import plugin as contact_plugin
    from embodied_project.strategies.metric_stack import plugin as stack_plugin
    frozen = read(directory / "deployment.json")
    runtime = directory / "runtime"
    item = frozen["selected"][task]
    require(digest(runtime / item["actor"]) == item["sha256"], "Deployed actor hash differs from selection")
    verify_files(runtime, item["assets"])
    module = stack_plugin if item["controller"] == "metric_stack" else contact_plugin
    return module.course_policy(task, artifact=item["actor"], calibration=calibration, device=device,
                                root=runtime, **item["controls"])
