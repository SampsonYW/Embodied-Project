"""Collection, fits and asset bindings used by the three published visual systems."""
import json
import os
from pathlib import Path

import yaml

from embodied_project.artifacts import digest
from embodied_project.workspace import write_json


TASKS = ("lift", "stack", "sort")


def read(path):
    return json.loads(path.read_bytes())


def front_steps(root, out, device, *, new_wrist=False):
    config = yaml.safe_load((root/"configs/training/vision.yaml").read_bytes())
    front = config["front"]
    audits = {task: [root / "datasets/vision" / task / group / "labels.json"
                     for group in ("rollouts", "coverage")] for task in TASKS}
    parent = root / "models/initial/front-shared/best.pt"
    for name, labels in (("lift", audits["lift"]), ("stack-transfer", audits["stack"]),
                         ("shared", sum((audits[t] for t in TASKS), []))):
        yield "vision.fit_front", dict(audit=labels, output=out/"front"/name, batch_size=front["batch_size"], **front["transfer"],
                                       initialize_from=parent, device=device)
    initial = out/"front/stack-initial"
    yield "vision.fit_front", dict(audit=audits["stack"], output=initial, batch_size=front["batch_size"], **front["direct"], device=device)
    yield "vision.fit_front", dict(audit=audits["stack"], output=out/"front/stack-direct", batch_size=front["batch_size"],
                                   **front["continued"], warm_start=initial/"best.pt", device=device)
    base = out/"wrist/sort/bundle.json" if new_wrist else root/"models/vision/front/bases/sort/bundle.json"
    source = root/"datasets/vision/sort/rollouts"
    yield "vision.fit_front_calibration", dict(data=[source/"data", source/"deployed-data"],
                                               base_bundle=base, output=out/"front/sort", device=device, **config["sort_front"])


def wrist_steps(root, out, device):
    settings = yaml.safe_load((root/"configs/training/vision.yaml").read_bytes())
    outline = root/"models/initial/outline.pt"
    config = root/"configs/training/vision"
    lift = read(config/"lift-wrist-collection.json")
    for job in lift["jobs"]:
        yield "vision.collect_lift", dict(actor=root/lift["actor"], output=out/"scenes/lift", device=device, **job)
    yield "vision.fit_lift", dict(data=out/"scenes/lift", output=out/"wrist/lift", vision=outline, device=device,
                                  **settings["lift_wrist"])
    for task, first in (("stack", 12000000), ("sort", 15000000)):
        for split, offset, count, initial in (
                ("training", 0, 576, False), ("training", 60000, 2304, True),
                ("validation", 120000, 144, False), ("validation", 180000, 288, True),
                ("blind", 240000, 96, False), ("blind", 300000, 192, True)):
            yield "vision.collect_wrist", dict(task=task, detector=outline, output=out/"scenes"/task, split=split,
                                               first=first+offset, count=count, initial_only=initial, device=device)
        yield "vision.fit_wrist", dict(task=task, detector=outline, lift_init=out/"wrist/lift/best.pt",
                                       data=out/"scenes"/task, output=out/"wrist"/task, device=device, **settings["task_wrist"])


def alignment_steps(root, out, device, workers, *, new_wrist=False):
    settings = yaml.safe_load((root/"configs/training/vision.yaml").read_bytes())
    yield "imitation.collect_placement", dict(prefix=root/"models/initial/stack-alignment-rollin.pt",
        output=out/"alignment/collection", alignment_data=out/"scenes/alignment", recorder_only=True,
        train_seed=40000000, validation_seed=40210000, train_layouts=384, validation_layouts=96,
        workers=workers, device=device)
    wrist = out/"wrist/stack/bundle.json" if new_wrist else root/"models/vision/stack/bundle.json"
    yield "vision.fit_alignment", dict(bundle=wrist, data=out/"scenes/alignment", output=out/"alignment/fit",
        exclude_report=root/"configs/training/vision/stack-alignment-exclusions.json", device=device, **settings["stack_alignment"])


def reference(path, base):
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:  # Windows volumes with no common relative path
        return path.resolve().as_posix()


def bind_models(root, out):
    """Publish newly fitted sensor manifests and a BC recipe pointing only to this fit."""
    from embodied_project.perception.wrist.sensor import CONTROL_FORMAT, write_bundle

    write_bundle(root, out/"wrist/lift/best.pt", out/"wrist/lift/bundle.json")
    members = {"lift": [("task", "lift")], "stack": [("shared", "shared"), ("task", "stack-transfer"),
               ("task", "stack-direct")], "sort": [("calibrated", "sort")]}
    front = out/"front/vision.json"
    routes = {}
    for task, components in members.items():
        rows = []
        for kind, name in components:
            weight = out/"front"/name/"best.pt"
            row = dict(kind=kind, weights=reference(weight, front.parent), sha256=digest(weight))
            if kind == "calibrated":
                base = out/"wrist/sort/bundle.json"
                row.update(base_bundle=reference(base, front.parent), base_sha256=digest(base))
            rows.append(row)
        routes[task] = dict(colors=["red"] if task == "lift" else ["red", "green"], members=rows)
    write_json(front, dict(format="taskwise_supervised_front_v1", tasks=routes))
    ranges = root/"configs/perception/control/front-layout-ranges.json"
    recipe = yaml.safe_load((root/"configs/training/metric-imitation.yaml").read_bytes())
    for task in TASKS:
        bundle = out/"wrist"/task/"bundle.json"
        sensor = read(bundle)
        sensor.update(format=CONTROL_FORMAT, front=dict(path=reference(front, root), sha256=digest(front),
                      layout_ranges=reference(ranges, bundle.parent), layout_ranges_sha256=digest(ranges)))
        control = bundle.with_name("control.json")
        write_json(control, sensor)
        recipe["tasks"][task]["bundle"] = reference(control, root)
    alignment = out/"alignment/fit/best.pt"
    recipe["stack_placement"]["collect"]["alignment"] = reference(alignment, root)
    recipe["stack_placement"]["alignment_sha256"] = digest(alignment)
    (out/"imitation.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    return out/"imitation.yaml"
