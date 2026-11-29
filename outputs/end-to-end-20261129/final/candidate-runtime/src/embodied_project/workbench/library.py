"""Present recorded episodes through one clock and advertise only the available channels."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from embodied_project.evaluation.results import records
from embodied_project.data.trajectory import Trajectory
from embodied_project.experiments.manifest import manifest
from embodied_project.experiments.runs import components, directories, read_json, resolve_run, summary_row
from embodied_project.replay import Replay, available_episodes
from embodied_project.replay.store import episode_context
from embodied_project.tasks import TASKS
from embodied_project.workspace import write_json


@lru_cache(maxsize=12)
def eai(root, task):
    from embodied_project.data.eai import EaiDataset
    if task not in TASKS or not (root / "datasets/eai" / task / "meta/info.json").is_file():
        raise FileNotFoundError(task)
    return EaiDataset(root / "datasets/eai" / task, task=task)


def annotation(root, key):
    kind, name, _ = components(key, 3)
    if kind == "sim":
        local = root / "outputs/evaluation" / name / "annotations" / (key + ".json")
        if local.is_file():
            return read_json(local)
    return read_json(root / "outputs/review" / (key + ".json"), {"favorite": False, "tags": [], "note": ""})


def annotate(root, key, data):
    owner, _ = source(root, key)
    if not isinstance(data, dict) or not isinstance(data.get("note", ""), str) or type(data.get("favorite")) is not bool:
        raise ValueError("Invalid episode note or favorite")
    tags = data.get("tags", [])
    if not isinstance(tags, list) or len(tags) > 40 or any(not isinstance(t, str) or len(t) > 100 for t in tags):
        raise ValueError("Invalid tags")
    info = {"favorite": data["favorite"], "tags": list(dict.fromkeys(t.strip() for t in tags if t.strip())),
            "note": data.get("note", "")[:5000]}
    path = root / "outputs/review" / (key + ".json")
    if isinstance(owner, Path) and not path.is_file():
        path = owner / "annotations" / (key + ".json")
        path.parent.mkdir(exist_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, info)
    return info


def items(root):
    notes = {p.stem: read_json(p) for p in (root / "outputs/review").glob("*.json")}
    rows = []
    for task in TASKS:
        if not (root / "datasets/eai" / task / "meta/info.json").exists():
            continue
        dataset = eai(root, task)
        for index, record in sorted(dataset.episodes.items()):
            key = f"eai~{task}~{index}"
            rows.append({"id": key, "title": f"{task.title()} · 示教 {index:03d}", "source": "eai",
                         "task": task, "frames": record["length"], "fps": dataset.fps, **notes.get(key, {})})
    for key, path in directories(root, ("e",)):
        spec = manifest(path)
        notes.update({p.stem: read_json(p) for p in (path / "annotations").glob("*.json")})
        completed = {row["episode_id"]: row for row in records(path / "episodes.jsonl")}
        ids = {eid for eid, row in completed.items() if row.get("trajectory")}
        run = summary_row(key, path, spec)
        live = {}
        if run["state"] in ("running", "stopping"):
            published = set(available_episodes(path)) - completed.keys()
            live = {name: episode_context(path, name) for name in published}
            ids.update(published)
        for eid in sorted(ids):
            record = completed.get(eid) or live.get(eid, {})
            tid = f"sim~{path.name}~{eid}"
            rows.append({"controller_label": run["policy_labels"].get(record.get("controller")), "id": tid, "title": eid, "source": "simulation", "run": path.name, "run_title": run["title"],
                         "seed": record.get("seed"), "case": record.get("case"), "cell": record.get("cell"),
                         "perturbation": record.get("perturbation"), "controller": record.get("controller"),
                         "task": record.get("task", eid.split("--")[0]),
                         "frames": (record.get("replay") or {}).get("frames") or
                                   (record["steps"] + 1 if "steps" in record else None),
                         "status": record.get("status"), **notes.get(tid, {})})
    return rows


def source(root, key):
    kind, name, episode = components(key, 3)
    if kind == "eai" and episode.isdecimal():
        data = eai(root, name)
        index = int(episode)
        if index not in data.episodes:
            raise FileNotFoundError(key)
        return data, index
    if kind != "sim":
        raise FileNotFoundError(key)
    path = resolve_run(root, "e~" + name)
    if not ((path / "trajectories" / (episode + ".npz")).is_file()
            or (path / "replays" / ("ep-" + episode) / "scene.npz").is_file()):
        raise FileNotFoundError(key)
    return path, episode


@lru_cache(maxsize=12)
def _replay_revision(path, episode, file_id, mtime_ns):
    return Replay(path, episode)


def _replay(path, episode):
    # A restored or newly recorded episode may occupy the same public URL.
    stat = (path / "replays" / ("ep-" + episode) / "scene.npz").stat()
    return _replay_revision(path, episode, stat.st_ino, stat.st_mtime_ns)


def geometry(root, key, index=None):
    owner, episode = source(root, key)
    if not isinstance(owner, Path):
        raise FileNotFoundError("实机示教没有三维场景")
    if (owner / "replays" / ("ep-" + episode) / "scene.npz").is_file():
        replay = _replay(owner, episode)
        if index is None:
            return replay.geometry
        with np.load(replay.folder / f"step-{index:07d}.npz", allow_pickle=False) as data:
            return data["poses"]
    from . import pose_views
    return pose_views.geometry(owner / "trajectories" / (episode + ".npz"), index)


def timeline(root, key):
    owner, episode = source(root, key)
    common = {"id": key, "annotation": annotation(root, key), "orbit": False, "live": False, "media": {}}
    if not isinstance(owner, Path):
        t = owner.read_episode(episode)
        media = {c: {"url": f"/api/trajectory/{key}/video/{c}", "start_s": owner.video_location(episode, c)[1]}
                 for c in t.metadata["cameras"]}
        return dict(common, **t.timeline(), title=f"{owner.layout.task.title()} · 示教 {episode:03d}") | {"media": media, "view_source": "real"}
    trace = owner / "trajectories" / (episode + ".npz")
    folder = owner / "replays" / ("ep-" + episode)
    has_scene = (folder / "scene.npz").is_file()
    config = manifest(owner)["config"]
    policies = read_json(owner / "environment.json", {}).get("policies", {})

    def describe(row):
        controller = row.get("controller")
        info = policies.get(controller, {})
        case = next((item for job in config["jobs"] if job["task"] == row.get("task")
                     for item in job.get("cases", []) if item["name"] == row.get("case")), None)
        return {"configured_case": case, "policy": {"id": controller, "label": info.get("label", controller),
                                                    "description": info.get("description", "")}}

    if trace.is_file():
        record = next((r for r in records(owner / "episodes.jsonl") if r["episode_id"] == episode), {})
        context = {k: record[k] for k in ("case", "cell", "region", "perturbation", "status", "initial_positions_m",
                                          "initial_cube_yaw_deg", "actuation") if k in record}
        trajectory = Trajectory.load(trace)
        result = common | trajectory.timeline() | context | describe(record or trajectory.metadata) | {"title": episode}
        if has_scene:
            result.update(orbit=True, cameras=list(_replay(owner, episode).cameras), view_source="recorded")
        elif trajectory.orientations and "pose_replay" in trajectory.metadata:
            result.update(orbit=True, cameras=list(TASKS[result["task"]].cameras),
                          view_source=trajectory.metadata["pose_replay"]["origin"] + "_poses")
        return result
    if summary_row("e~" + owner.name, owner)["state"] not in ("running", "stopping"):
        raise FileNotFoundError("Trajectory was not published")
    replay = _replay(owner, episode)
    replay.refresh()
    times = [step / replay.fps for step in replay.steps]
    context = episode_context(owner, episode)
    return common | context | describe(context) | {"title": episode, "source": "simulation",
                     "episode_id": episode, "times": times, "cameras": list(replay.cameras), "fps": replay.fps, "live": True,
                     "orbit": True, "view_source": "recorded", "paths": {}, "joints": [], "states": [], "actions": [], "unit": ""}


def jpeg(image):
    buf = BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=86)
    return buf.getvalue()


@lru_cache(maxsize=24)
def _video_block(root, task, index, camera, start):
    from contextlib import closing
    from itertools import islice
    with closing(eai(root, task).video_frames(index, camera, start_frame=start)) as frames:
        return tuple(jpeg(Image.fromarray(rgb)) for rgb in islice(frames, 12))


def frame(root, key, index, camera, *, azimuth=60, elevation=25, zoom=1.0):
    owner, episode = source(root, key)
    if not isinstance(owner, Path):
        if not 0 <= index < owner.episodes[episode]["length"] or camera not in owner.layout.cameras:
            raise FileNotFoundError("Frame or camera unavailable")
        start = index // 12 * 12
        return _video_block(root, owner.layout.task, episode, camera, start)[index - start], "image/jpeg"
    if not (owner / "replays" / ("ep-" + episode) / "scene.npz").is_file():
        from . import pose_views
        trace = owner / "trajectories" / (episode + ".npz")
        return jpeg(pose_views.frame(trace, index, camera, azimuth, elevation, zoom)), "image/jpeg"
    replay = _replay(owner, episode)
    path = replay.folder / f"step-{index:07d}.npz"
    with np.load(path, allow_pickle=False) as data:
        if camera == "orbit":
            image = replay.geometry.orbit(data["poses"], azimuth, elevation, zoom)
            return jpeg(image), "image/jpeg"
        if camera not in replay.cameras:
            raise FileNotFoundError("Camera unavailable")
        return data[camera].tobytes(), "image/png"


def export_video(root, key):
    from embodied_project.replay.video import export_demonstration, export_replay
    owner, episode = source(root, key)
    folder = root / ".tmp/workbench-video"
    if isinstance(owner, Path):
        if not (owner / "replays" / ("ep-" + episode) / "scene.npz").is_file():
            from . import pose_views
            trace = owner / "trajectories" / (episode + ".npz")
            target = owner / "exports" / f"{key}-poses-{trace.stat().st_mtime_ns}.mp4"
            if not target.is_file():
                trajectory = Trajectory.load(trace)
                pose_views.export(trace, target, trajectory, TASKS[trajectory.metadata["task"]].cameras)
            return target
        replay = _replay(owner, episode)
        replay.refresh()
        if not replay.steps:
            raise ValueError("No camera frames available")
        filename = f"{key}-{len(replay.steps)}.mp4"
        target = folder / filename
        if not target.is_file():
            target = owner / "exports" / filename
        if not target.exists():
            export_replay(replay, target)
    else:
        paths = [owner.video_location(episode, c)[0] for c in owner.layout.cameras]
        stamp = max(p.stat().st_mtime_ns for p in paths)
        target = folder / f"{key}-{stamp}.mp4"
        if not target.exists():
            export_demonstration(owner, episode, target)
    return target
