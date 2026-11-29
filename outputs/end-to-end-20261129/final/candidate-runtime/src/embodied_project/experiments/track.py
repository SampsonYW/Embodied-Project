"""Stage finished experiment records and their referenced artifacts for Git."""
import argparse
from hashlib import sha256
import subprocess

from embodied_project.workspace import PROJECT_ROOT
from .runs import read_json, resolve_run


def experiment_files(root, run_ids):
    files, seen = set(), set()
    pending = list(run_ids)
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        path = resolve_run(root, key)
        if read_json(path / "run-state.json", {}).get("state") not in {"completed", "interrupted", "error"}:
            raise ValueError(f"Run is still active: {key}")
        request = read_json(path / "run.json")
        for name in ("run.json", "resolved.yaml", "environment.json", "run-state.json", "summary.json",
                     "episodes.jsonl", "metrics.jsonl", "result.json"):
            if (path / name).is_file():
                files.add(path / name)
        for relative in read_json(path / "result.json", {}).get("artifacts", {}).values():
            artifact = (path / relative).resolve()
            if not artifact.is_relative_to(path) or not artifact.is_file():
                raise ValueError(f"Missing local training artifact in {key}: {relative}")
            files.add(artifact)
        files.update((path / "trajectories").glob("*.npz"))
        pending.extend(source["id"] for source in request.get("training_runs", {}).values())
        for job in request["config"].get("jobs", []):
            params = job.get("parameters", {})
            if params.get("artifact") and params.get("sha256"):
                model = (root / params["artifact"]).resolve()
                if not model.is_relative_to(root) or not model.is_file():
                    raise ValueError(f"Missing model for {key}: {model}")
                with model.open("rb") as stream:
                    digest = sha256()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != params["sha256"]:
                    raise ValueError(f"Model fingerprint differs from {key}: {model}")
                files.add(model)
    relative_files = []
    for file in sorted(files):
        if not file.resolve().is_relative_to(root):
            raise ValueError(f"Artifact outside workspace: {file}")
        relative_files.append(file.relative_to(root).as_posix())
    return relative_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run IDs from the workbench, such as e~... or t~...")
    args = parser.parse_args()
    paths = experiment_files(PROJECT_ROOT, args.runs)
    subprocess.run(["git", "--literal-pathspecs", "add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul"],
                   cwd=PROJECT_ROOT, input=b"\0".join(p.encode("utf-8") for p in paths), check=True)
    print(f"Staged {len(paths)} experiment files.")


if __name__ == "__main__":
    main()
