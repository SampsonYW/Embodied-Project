"""Regression checks for the published policies, archived reports and reproducible entry points."""
import argparse
from importlib import import_module
import json
import shutil

import pytest
import yaml

from embodied_project.artifacts import digest, manifest
from embodied_project.deployment.__main__ import verify
from embodied_project.deployment.release import verify_job
from embodied_project.training.vision.recipe import alignment_steps, bind_models, front_steps, wrist_steps
from embodied_project.workspace import PROJECT_ROOT


def test_published_assets_trajectories_and_paired_physics():
    verify(PROJECT_ROOT)
    for condition in ("normal", "strong"):
        path = PROJECT_ROOT / f"configs/evaluation/course-{condition}.yaml"
        for job in yaml.safe_load(path.read_bytes())["jobs"]:
            verify_job(job, PROJECT_ROOT)
            job["parameters"]["artifact"] = "models/policies/other.pt"
            with pytest.raises(ValueError, match="published"):
                verify_job(job, PROJECT_ROOT)


def test_workbench_rerun_retains_archived_source_and_selected_episode(monkeypatch):
    from embodied_project.experiments import jobs

    key = "e~course-release-73ff4fe627ee69d8-sort-strong"
    record = jobs.read_run(PROJECT_ROOT, key)
    selected = {"episode_ids": [record["episodes"][0]["episode_id"]]}

    def submit(root, payload, *, parent, released_source):
        assert parent == key and released_source == record["request"]["provenance"]
        assert payload["selection"] == selected and jobs.validate(root, payload)["planned"] == 1
        return parent

    monkeypatch.setattr(jobs, "submit", submit)
    assert jobs.rerun(PROJECT_ROOT, key, selected) == key


def test_vision_plan_uses_each_collectors_actual_arguments(tmp_path, monkeypatch):
    seen = set()
    steps = [*wrist_steps(PROJECT_ROOT, tmp_path, "cpu"), *front_steps(PROJECT_ROOT, tmp_path, "cpu"),
             *alignment_steps(PROJECT_ROOT, tmp_path, "cpu", 1)]
    parse = argparse.ArgumentParser.parse_args

    class Parsed(Exception):
        pass

    for name, options in steps:
        if name in seen:
            continue
        seen.add(name)
        args = []
        for key, value in options.items():
            if value is not False:
                args.append("--" + key.replace("_", "-"))
                if value is not True:
                    args.extend(map(str, value if isinstance(value, list) else [value]))

        def check(parser, *unused, **kwargs):
            parse(parser, args)
            raise Parsed

        with monkeypatch.context() as patch:
            patch.setattr(argparse.ArgumentParser, "parse_args", check)
            with pytest.raises(Parsed):
                import_module("embodied_project.training." + name).main()


def test_regenerated_visuals_bind_to_a_new_imitation_recipe(tmp_path):
    from embodied_project.perception.wrist.sensor import MetricSensor, write_bundle

    root = PROJECT_ROOT
    release = manifest(root)
    front = root/"models/vision/front"
    published = json.loads((front/"vision.json").read_bytes())["tasks"]
    names = {"lift": ["lift"], "stack": ["shared", "stack-transfer", "stack-direct"], "sort": ["sort"]}
    for task in names:
        wrist = tmp_path/"wrist"/task
        wrist.mkdir(parents=True)
        source = {"lift": root/"models/vision/lift-wrist.pt", "stack": root/"models/vision/stack/best.pt",
                  "sort": front/"bases/sort/best.pt"}[task]
        shutil.copyfile(source, wrist/"best.pt")
        write_bundle(root, wrist/"best.pt", wrist/"bundle.json")
        for name, member in zip(names[task], published[task]["members"], strict=True):
            target = tmp_path/"front"/name
            target.mkdir(parents=True)
            shutil.copyfile(front/member["weights"], target/"best.pt")
    alignment = tmp_path/"alignment/fit/best.pt"
    alignment.parent.mkdir(parents=True)
    shutil.copyfile(root/"models/vision/stack-alignment.pt", alignment)
    recipe = yaml.safe_load(bind_models(root, tmp_path).read_bytes())
    for task, options in recipe["tasks"].items():
        assert MetricSensor(root, options["bundle"], "cpu").task == task
        assert release["tasks"][task]["sha256"] == digest(root/release["tasks"][task]["actor"])
    assert recipe["stack_placement"]["alignment_sha256"] == digest(alignment)
