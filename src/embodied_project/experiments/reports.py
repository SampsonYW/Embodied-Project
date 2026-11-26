"""Manage completed local evaluation and capture runs as whole directories."""
import os
from pathlib import Path, PureWindowsPath
import shutil
from threading import RLock

from embodied_project.workspace import write_json
from .manifest import manifest
from .process import alive
from .runs import components, directories, read_json, summary_row


class ReportConflict(Exception):
    """The requested change conflicts with a live run, an open file or another edit."""


# A workbench may serve multiple browser tabs concurrently.
catalog_lock = RLock()
_ACTIVE = {"running", "queued", "stopping"}


def _local(path):
    if path.resolve() != path:
        raise ValueError("该运行路径包含重定向，无法在工作台管理。")
    return path


def _paths(root, key):
    prefix, name = components(key, 2)
    if prefix != "e":
        raise ValueError("报告管理仅适用于评测和轨迹采集。")
    if name.endswith(".") or PureWindowsPath(name).is_reserved():
        raise ValueError("无效的运行编号。")
    outputs = Path(root).resolve() / "outputs"
    return _local(outputs / "evaluation" / name), _local(outputs / "trash" / "evaluation" / name)


def _report(path):
    _local(path / "run.json")
    spec = manifest(path)
    if spec is None:
        raise FileNotFoundError("找不到该报告。")
    if spec["kind"] not in {"evaluation", "capture"}:
        raise ValueError("报告管理仅适用于评测和轨迹采集。")
    return spec


def _finished(key, path, spec=None):
    spec = spec or _report(path)
    state = summary_row(key, path, spec)["state"]
    worker = read_json(path / "worker.json", {})
    if state not in {"completed", "error", "interrupted"} or (
            worker.get("state") in _ACTIVE and alive(worker.get("pid"))):
        raise ReportConflict("运行尚未结束，请等作业结束后再管理报告。")
    return spec


def _move(source, target):
    if os.path.lexists(target):
        raise ReportConflict("目标位置已有同编号记录。")
    target.parent.mkdir(exist_ok=True, parents=True)
    try:
        source.rename(target)
    except (PermissionError, FileExistsError) as exc:
        raise ReportConflict("目标位置已有记录或文件正在使用，请稍后重试。") from exc


def rename(root, key, title):
    if (not isinstance(title, str) or not title.strip() or len(title.strip()) > 140
            or not title.strip().isprintable()):
        raise ValueError("报告名称需为 1 到 140 个可显示字符。")
    title = title.strip()
    with catalog_lock:
        path, _ = _paths(root, key)
        spec = _finished(key, path)
        write_json(path / "run.json", dict(spec, title=title))
    return {"id": key, "title": title}


def _collect_sidecars(root, path):
    # Files published by the standalone review and video-export tools use the full
    # trajectory ID. Bring only this run's attachments into the same atomic move.
    prefix = f"sim~{path.name}~"
    for directory, destination, extension in (
            ("outputs/review", "annotations", ".json"), (".tmp/workbench-video", "exports", ".mp4")):
        source = _local(root / directory)
        for sidecar in source.glob(prefix + "*" + extension):
            _local(sidecar)
            if sidecar.is_file():
                _move(sidecar, _local(path / destination / sidecar.name))


def move_to_trash(root, key):
    root = Path(root).resolve()
    with catalog_lock:
        path, archived = _paths(root, key)
        _finished(key, path)
        if archived.exists():
            raise ReportConflict("回收站中已有同编号报告。")
        for training_id, directory in directories(root):
            if not training_id.startswith("t~"):
                continue
            training = manifest(directory)
            dataset = training["config"].get("dataset")
            if dataset and (root / dataset).resolve().is_relative_to(path):
                if summary_row(training_id, directory, training)["state"] in _ACTIVE:
                    raise ReportConflict("有训练作业正在使用这次运行的轨迹，请在训练结束后重试。")
        _collect_sidecars(root, path)
        _move(path, archived)
    return {"id": key}


def list_trash(root):
    results = []
    with catalog_lock:
        folder = _local(Path(root).resolve() / "outputs" / "trash" / "evaluation")
        for entry in folder.glob("*/run.json"):
            key = "e~" + entry.parent.name
            _, path = _paths(root, key)
            spec = _report(path)
            row = summary_row(key, path, spec)
            if "purging" in spec:
                row.update(state=spec["purging"], purging=True)
            results.append(row)
    return sorted(results, key=lambda row: row["started_at"], reverse=True)


def restore(root, key):
    with catalog_lock:
        path, archived = _paths(root, key)
        spec = _report(archived)
        if "purging" in spec:
            raise ReportConflict("该报告已开始永久删除，请重试永久删除。")
        _finished(key, archived, spec)
        _move(archived, path)
    return {"id": key}


def purge(root, key):
    with catalog_lock:
        _, archived = _paths(root, key)
        spec = _report(archived)
        # Keep the manifest until all payload files have been removed. If an open
        # Windows handle interrupts deletion, the same request can safely resume.
        ticket = archived / "run.json"
        if "purging" not in spec:
            _finished(key, archived, spec)
            spec["purging"] = summary_row(key, archived, spec)["state"]
            write_json(ticket, spec)
        try:
            for child in archived.iterdir():
                if child == ticket:
                    continue
                if child.is_symlink() or not child.is_dir():
                    child.unlink()
                elif child.resolve() != child:  # Windows directory junction
                    child.rmdir()
                else:
                    shutil.rmtree(child)
            ticket.unlink()
            try:
                archived.rmdir()
            except OSError:
                write_json(ticket, spec)
                raise
        except PermissionError as exc:
            raise ReportConflict("有文件正在使用，关闭该录像或文件后可重试永久删除。") from exc
    return {"id": key}
