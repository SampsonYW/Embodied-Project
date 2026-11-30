"""Programmatic job submission and recipe management for local clients."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from threading import Lock

from flask import jsonify, request
import yaml

from embodied_project.experiments import jobs
from embodied_project.experiments.runs import components, directories, summary_row
from embodied_project.tasks import TASKS
from .vocabulary import catalog, task_info


def available_datasets(root):
    datasets = [dict(task=k, path=f"datasets/eai/{k}", label="实机示教 · " + task_info(k)["label"]) for k in TASKS
                if (root / f"datasets/eai/{k}/meta/info.json").is_file()]
    for run_id, directory in directories(root, ("e",)):
        trace_dir = directory / "trajectories"
        tasks = {p.stem.split("--")[0] for p in trace_dir.glob("*.npz")} & TASKS.keys()
        run = summary_row(run_id, directory)
        for task in sorted(tasks):
            datasets.append({"task": task, "path": directory.relative_to(root).as_posix(),
                             "run_id": run_id, "label": run["title"]})
    counts = Counter((d["task"], d["label"]) for d in datasets)
    for dataset in datasets:
        if "run_id" in dataset and counts[dataset["task"], dataset["label"]] > 1:
            dataset["label"] += " · " + dataset["run_id"][-8:]
    return datasets


def capabilities(root, kind=None):
    from embodied_project.plugins import describe

    if kind not in (None, "training", "evaluation", "capture"):
        raise ValueError("Unknown job type")
    data = dict(catalog(), policies=[], trainers=[], datasets=[], unavailable=[])

    def installed(group, registry):
        for key in registry:
            try:
                data[group].append(describe(registry[key]))
            except (ImportError, AttributeError, OSError, ValueError) as exc:
                data["unavailable"].append({"group": group, "id": key, "error": str(exc)})

    if kind in (None, "capture"):
        from embodied_project.controllers.demonstrations import DEMOS
        for task in data["tasks"]:
            task["capture_defaults"] = {"controller": "scripted", "seeds": [DEMOS[task["id"]].seed]}
    if kind != "training":
        from embodied_project.policy import policies
        installed("policies", policies(root))
    if kind in (None, "training"):
        from embodied_project.training.registry import trainers
        installed("trainers", trainers(root))
        data["datasets"] = available_datasets(root)
    return data


def register_job_api(app, root, stable_catalog):
    recipe_lock = Lock()

    @app.get("/api/capabilities")
    @stable_catalog
    def options():
        return capabilities(root, request.args.get("kind"))

    @app.get("/api/datasets")
    @stable_catalog
    def datasets():
        return jsonify(available_datasets(root))

    def recipe_path(name):
        components(name, 1)
        folder = (root / "configs/evaluation").resolve()
        path = (folder / (name + ".yaml")).resolve()
        if path.parent != folder:
            raise ValueError("Invalid recipe name")
        return path

    def describe_recipe(path):
        from embodied_project.evaluation.config import parse_suite
        text = path.read_text(encoding="utf-8")
        record = {"id": path.stem, "text": text, "version": sha256(text.encode()).hexdigest()}
        try:
            record["config"] = parse_suite(text, root=root)
        except (ImportError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
            record.update(config={}, error=str(exc))
        return record

    @app.get("/api/recipes")
    def recipes():
        return jsonify([describe_recipe(p) for p in sorted((root / "configs/evaluation").glob("*.yaml"))])

    @app.put("/api/recipes/<name>")
    def save_recipe(name):
        from embodied_project.evaluation.config import parse_suite
        from tempfile import NamedTemporaryFile
        path = recipe_path(name)
        data = request.get_json()
        source = data.get("text")
        if not isinstance(source, str):
            raise ValueError("Provide a YAML recipe")
        parse_suite(source, root=root)
        with recipe_lock:
            prior = describe_recipe(path)["version"] if path.exists() else None
            if data.get("version") != prior:
                return jsonify(error="配方已发生变化，请刷新或另存。"), 409
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                stream.write(source)
            Path(stream.name).replace(path)
        return describe_recipe(path)

    def submission():
        data = request.get_json()
        if isinstance(data, dict) and "recipe_text" in data:
            data["config"] = yaml.safe_load(data.pop("recipe_text"))
        return data

    @app.post("/api/validate")
    def preflight():
        return jobs.validate(root, submission())

    @app.post("/api/runs")
    @stable_catalog
    def launch():
        return jobs.submit(root, submission()), 202
