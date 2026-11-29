"""Run a course evaluation in the workbench and retain the experiment's portable archive."""
import json
import os
from filecmp import cmp
from pathlib import Path
from shutil import copy2, copytree

from embodied_project.workspace import new_run_path
from .runner import run_suite


def archive_report(directory, archive):
    def copy_record(source, target):
        # Trajectory arrays and recorded frames are immutable after publication.
        if Path(source).suffix == ".npz":
            if Path(target).exists():
                if os.path.samefile(source, target) or cmp(source, target, shallow=False):
                    return target
                raise FileExistsError(f"Archive already contains a different recording: {target}")
            try:
                os.link(source, target)
                return target
            except OSError:
                pass
        return copy2(source, target)

    copytree(directory, archive, copy_function=copy_record, dirs_exist_ok=True)


def run_course_report(config, *, archive, title, root, workers=1):
    archive = Path(archive)
    archive.mkdir(parents=True, exist_ok=True)
    if any(archive.iterdir()):
        raise FileExistsError(f"Course evaluation archive already contains files: {archive}")
    public = new_run_path(root / "outputs/evaluation")
    # Create exclusively before publishing the destination or launching the simulation.
    receipt = archive / "workbench.json"
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump({"run_id": "e~" + public.name, "directory": public.relative_to(root).as_posix()}, stream)
    try:
        run_suite(config, output_dir=public, title=title, workers=workers, root=root)
    finally:
        if public.is_dir():
            # Phase selection, packaging and transfers use the archived trajectories and manifests.
            # Only the workbench directory is written while the simulation is running.
            archive_report(public, archive)
    return archive
