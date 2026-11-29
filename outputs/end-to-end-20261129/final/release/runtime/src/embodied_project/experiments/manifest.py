"""The on-disk contract shared by submissions, synchronous runs and manual collection."""
from datetime import datetime, timezone
import json

from embodied_project.workspace import write_json


def create_manifest(directory, kind, config, *, title="", workers=1, selection=None, parent=None, planned=None,
                    training_runs=None, provenance=None):
    data = {"format": 1, "kind": kind, "config": config, "title": title or directory.name,
            "created_at": datetime.now(timezone.utc).isoformat(), "workers": workers,
            "selection": selection or {}, "parent": parent, "planned": planned}
    if training_runs:
        data["training_runs"] = training_runs
    if provenance is not None:
        data["provenance"] = provenance
    write_json(directory / "run.json", data)
    return data


def manifest(directory):
    path = directory / "run.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_bytes())
    return data if data.get("format") == 1 else None
