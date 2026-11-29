"""Publish the selected actor's independent physics audit in the native evaluation format."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from embodied_project.evaluation.control import RunControl
from embodied_project.evaluation.report import summarize
from embodied_project.experiments.manifest import create_manifest
from embodied_project.strategies.control.simulation import CAMERA_RANGES, sample_case
from embodied_project.workspace import new_run_path, write_json


@dataclass(frozen=True)
class AuditRecording:
    directory: Path
    controller: str
    weights_sha256: str

    def begin(self, task, case, physics, state):
        from embodied_project.sim.recording import SimulationRecorder

        episode_id = f"{task}--independent_strong--x0-y0-s{case.layout_seed}"
        effects = json.loads(json.dumps(dict(scene=case.scene, mounts=case.mounts, images=case.optics),
                                        default=lambda a: a.tolist()))
        episode = dict(episode_id=episode_id, seed=case.layout_seed, controller=self.controller, perturbation=effects)
        writer = SimulationRecorder(self.directory, "trajectory")
        env = physics.env
        writer(episode, env, 0, state, {})

        def observe(observation, info):
            writer(episode, env, info["elapsed_steps"], observation, info)

        def finish(steps):
            if len(writer.times) != steps + 1:
                raise ValueError(f"Incomplete audit trajectory for {episode_id}")
            writer.finalize(episode_id)
            return writer.trace

        physics.observe_transition = observe
        return finish


def _case(noise):
    ranges = {key: [-CAMERA_RANGES[source], CAMERA_RANGES[source]] for key, source in (
        ("front_translation_mm", "translation_mm"), ("front_rotation_deg", "rotation_deg"),
        ("radial_k1", "radial_k1"), ("exposure_ev", "exposure_ev"))}
    return dict(name="independent_strong", label="独立强扰动", robot={"action_noise_std_rad": noise},
                description="前视和腕部相机分别随机安装与成像，方块朝向、质量和摩擦系数随布局变化。",
                randomization=dict(ranges, cube_yaw_deg=[-180, 180]))


def _episode(task, controller, row, noise):
    seed = row["seed"]
    if row["partial"] or row["stochastic"] or row["strength"] != 1 or type(row["success"]) is not bool:
        raise ValueError(f"Expected a completed deterministic strong evaluation on {seed}")
    condition = row.get("condition", row)
    case = sample_case(task, np.random.default_rng(seed), row["strength"])
    if case.actuator_seed != condition["actuator_seed"]:
        raise ValueError(f"Saved noise seed differs from the physical audit on {seed}")
    name = "independent_strong"
    layout = f"x0-y0-s{seed}"
    timeout = row.get("course_timeout", row.get("truncated"))
    reason = "success" if row["success"] else "time_limit" if timeout else "terminated"
    diagnostics = {k: row[k] for k in ("decisions", "shaped_return", "final_supported", "final_xy_m",
        "final_gap_m", "peak_red_m", "final_red_in_target", "final_green_in_target") if row.get(k) is not None}
    diagnostics.update(row.get("stage_feedback", {}))
    diagnostics["condition_sha256"] = condition.get("sha256") or row["condition_sha256"]
    return dict(task=task, case=name, controller=controller, seed=seed, cell=[0, 0], region=[[0, 0], [1, 1]],
                layout_id=layout, episode_id=f"{task}--{name}--{layout}", steps=row["steps"],
                status="success" if row["success"] else "failure", termination_reason=reason,
                metrics={"success": row["success"]}, diagnostics=diagnostics, trajectory=row.get("trajectory"), replay=None,
                observation_source="camera", actuation={"seed": case.actuator_seed, "std_rad": noise},
                perturbation=dict(name=name, scene=case.scene, mounts=case.mounts, images=case.optics))


@contextmanager
def strong_report(root, archive, task, controller, actor, seeds, noise, device, workers,
                  *, title=None, public=None, recording_required=False, feedback=None):
    """Mirror only completed episodes from the frozen winner. The sampler owns physics and scoring."""
    public = public or new_run_path(root / "outputs/evaluation")
    public.mkdir(parents=True, exist_ok=False)
    case = _case(noise)
    parameters = {"artifact": str(actor["path"]), "sha256": actor["sha256"], "device": device}
    if feedback is not None:
        parameters["feedback"] = feedback
    if actor.get("retry_monitor_sha256"):
        parameters["retry_monitor_sha256"] = actor["retry_monitor_sha256"]
    config = {"jobs": [dict(task=task, controller=controller, cases=[case], seeds=seeds,
        parameters=parameters,
        recording="trajectory" if recording_required else "none")]}
    # This sampler uses randomized bodies and wrist cameras beyond the standard course recipe.
    # Without a course grid the workbench displays results without offering a mismatched rerun.
    create_manifest(public, "evaluation", config, title=title or f"{task.title()} · 入选策略 · 独立强扰动",
                    planned=len(seeds), workers=workers)
    write_json(Path(archive) / "strong-workbench.json", {"run_id": "e~" + public.name,
               "directory": public.relative_to(root).as_posix(), "weights_sha256": actor["weights_sha256"]})
    control = RunControl(public, len(seeds), Path(archive) / "protocol.json", workers, {task: [case["name"]]})
    rows = []
    with (public / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        def append(raw):
            if raw["weights_sha256"] != actor["weights_sha256"]:
                return
            if len(rows) >= len(seeds) or raw["seed"] != seeds[len(rows)]:
                raise ValueError("Selected audit contains a duplicate, missing or unexpected layout")
            row = _episode(task, controller, raw, noise)
            if recording_required or row["trajectory"]:
                expected = f"trajectories/{row['episode_id']}.npz"
                if row["trajectory"] != expected or not (public / expected).is_file():
                    raise ValueError(f"Audit trajectory has not been published for {row['episode_id']}")
            stream.write(json.dumps(row, allow_nan=False, default=lambda a: a.tolist()) + "\n")
            stream.flush()
            rows.append(row)
            control.record(row)

        try:
            yield append, public / "stop.request"
            if len(rows) != len(seeds):
                raise ValueError(f"Incomplete selected audit: {len(rows)}/{len(seeds)}")
        except BaseException as error:
            write_json(public / "summary.json", summarize(rows, len(seeds)))
            control.finish("interrupted" if control.stop_requested() else "error", str(error))
            raise
        else:
            write_json(public / "summary.json", summarize(rows, len(seeds)))
            control.finish("completed")
    if recording_required:
        from embodied_project.evaluation.publication import archive_report
        archive_report(public, Path(archive) / "strong-report")
