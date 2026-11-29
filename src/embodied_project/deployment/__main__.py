"""Verify the published solution or repeat its native and camera-perturbed evaluations."""
import argparse
import json
from pathlib import Path

from embodied_project.workspace import PROJECT_ROOT
from embodied_project.deployment.release import manifest, verify_files, verify_job


def reports(root):
    return json.loads((root / "outputs/evaluation/index.json").read_bytes())


def verify(root):
    data = manifest(root)
    verify_files(root, data["files"])
    verify_files(root, json.loads((root / "models/initial/checksums.json").read_bytes()))
    for task, conditions in reports(root).items():
        resets = {}
        for condition, report in conditions.items():
            path = root / "outputs/evaluation" / report["directory"]
            verify_files(path, report["files"])
            request = json.loads((path / "run.json").read_bytes())
            verify_job(request["config"]["jobs"][0], root)
            rows = [json.loads(line) for line in (path / "episodes.jsonl").read_bytes().splitlines()]
            if ([r["seed"] for r in rows] != data["tasks"][task]["seeds"]
                    or len(rows) != 50 or sum(r["status"] == "success" for r in rows) != report["successes"]
                    or any(r["actor_sha256"] != data["tasks"][task]["sha256"]
                           or r["trajectory"] not in report["files"] for r in rows)):
                raise ValueError(f"Inconsistent final report: {task}/{condition}")
            resets[condition] = [r["physical_reset_sha256"] for r in rows]
            print(f"{task}/{condition}: {report['successes']}/{len(rows)}")
        if resets["normal"] != resets["strong"]:
            raise ValueError(f"Unpaired physical initial states: {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--task", choices=("lift", "stack", "sort"), required=True)
    evaluate.add_argument("--condition", choices=("normal", "strong"), required=True)
    evaluate.add_argument("--seed", type=int, action="append", help="Override the published 50 seeds")
    evaluate.add_argument("--workers", type=int, default=1)
    evaluate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluate.add_argument("--output", type=Path, help="New report directory")
    args = parser.parse_args()
    if args.command == "verify":
        verify(PROJECT_ROOT)
        return
    from embodied_project.evaluation.runner import run_suite

    name = reports(PROJECT_ROOT)[args.task][args.condition]["directory"]
    path = PROJECT_ROOT / "outputs/evaluation" / name / "run.json"
    config = json.loads(path.read_bytes())["config"]
    job = config["jobs"][0]
    job["parameters"]["device"] = args.device
    if args.seed:
        job["seeds"] = args.seed
    result = run_suite(config, output_dir=args.output, workers=args.workers, title=f"{args.task} · {args.condition}")
    if json.loads((result / "summary.json").read_bytes())["errors"]:
        raise SystemExit(f"Evaluation failed. See {result}")
    print(result)


if __name__ == "__main__":
    main()
