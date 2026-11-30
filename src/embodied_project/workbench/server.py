"""HTTP boundary for the local workbench. The browser never opens workspace files."""
from functools import wraps
from io import StringIO
import math
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from flask import Flask, Response, abort, jsonify, request, send_file
import yaml

from embodied_project.evaluation.details import write_csv
from embodied_project.experiments import jobs, reports
from embodied_project.experiments.runs import list_runs, read_run, resolve_run
from embodied_project.workspace import PROJECT_ROOT
from . import library
from .job_api import register_job_api
from .course_results import course_results
from .report_data import actor_provenance, report_directory, report_policies
from .vocabulary import catalog


def create_app(root=PROJECT_ROOT):
    root = Path(root).resolve()
    app = Flask(__name__, static_folder="web", static_url_path="")
    app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost", "[::1]"]
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
    app.json.ensure_ascii = False
    app.json.sort_keys = False
    video_lock = Lock()

    def stable_catalog(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            with reports.catalog_lock:
                return view(*args, **kwargs)
        return wrapped

    register_job_api(app, root, stable_catalog)

    @app.before_request
    def validate_origin():
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("Origin")
            if origin:
                address = urlsplit(origin)
                if address.netloc != request.host or address.scheme != request.scheme:
                    abort(403)
            if not request.is_json:
                abort(415)

    @app.errorhandler(ValueError)
    @app.errorhandler(TypeError)
    @app.errorhandler(yaml.YAMLError)
    def bad_request(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(FileNotFoundError)
    @app.errorhandler(KeyError)
    @app.errorhandler(IndexError)
    def missing(error):
        return jsonify(error=str(error)), 404

    @app.errorhandler(reports.ReportConflict)
    def report_conflict(error):
        return jsonify(error=str(error)), 409

    @app.errorhandler(ImportError)
    def dependency(error):
        return jsonify(error=f"本机缺少运行依赖。{error}"), 503

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/api/catalog")
    def public_catalog():
        return catalog()

    @app.get("/api/course")
    @stable_catalog
    def course():
        return course_results(root)

    @app.get("/api/trajectories")
    @stable_catalog
    def trajectories():
        return jsonify(library.items(root))

    @app.get("/api/trajectory/<key>")
    def trajectory(key):
        return library.timeline(root, key)

    @app.put("/api/trajectory/<key>/annotation")
    @stable_catalog
    def annotation(key):
        return library.annotate(root, key, request.get_json())

    @app.get("/api/trajectory/<key>/export.mp4")
    def export_video(key):
        with video_lock:
            path = library.export_video(root, key)
        return send_file(path, as_attachment=True, download_name=key + ".mp4", mimetype="video/mp4")

    @app.get("/api/trajectory/<key>/video/<camera>")
    def video(key, camera):
        dataset, episode = library.source(root, key)
        if isinstance(dataset, Path):
            raise FileNotFoundError("No video stream")
        path, _ = dataset.video_location(episode, camera)
        if not path.is_file():
            raise FileNotFoundError("请将课程原包的 videos 目录放到该任务的本机数据目录。")
        return send_file(path, mimetype="video/mp4", conditional=True)

    @app.get("/api/trajectory/<key>/frame/<int:index>/<camera>")
    def frame(key, index, camera):
        vals = [float(request.args.get(k, default)) for k, default in (("az", 60), ("el", 25), ("zoom", 1))]
        if not all(math.isfinite(v) for v in vals) or not 0.1 <= vals[2] <= 10:
            raise ValueError("Invalid view")
        image, mime = library.frame(root, key, index, camera, azimuth=vals[0], elevation=vals[1], zoom=vals[2])
        return Response(image, mimetype=mime, headers={"Cache-Control": "private, no-cache"})

    @app.get("/api/trajectory/<key>/scene")
    def scene(key):
        mesh = library.geometry(root, key)
        return {name: getattr(mesh, name).tolist() for name in ("vertices", "owners", "faces", "colors", "rectangles", "origin")} | {"scale": float(mesh.scale)}

    @app.get("/api/trajectory/<key>/poses/<int:index>")
    def scene_poses(key, index):
        # WebGL takes column-major matrices. Each rigid body occupies 16 little-endian floats.
        poses = library.geometry(root, key, index).transpose(0, 2, 1).astype("<f4", copy=False)
        return Response(poses.tobytes(), mimetype="application/octet-stream")

    @app.get("/api/runs")
    @stable_catalog
    def runs():
        return jsonify(report_directory(root) if request.args.get("scope") == "reports" else list_runs(root))

    @stable_catalog
    def get_detail(key):
        result = read_run(root, key)
        result["report_policies"] = report_policies(result["config"], result["environment"], actor_provenance(root))
        if result["kind"] != "training" and result["state"] in {"running", "stopping"}:
            from embodied_project.replay import available_episodes
            folder = resolve_run(root, key)
            finished = {episode["episode_id"] for episode in result["episodes"]}
            result["recordings"] = [{"episode": name, "id": f"sim~{folder.name}~{name}"}
                                    for name in available_episodes(folder) if name not in finished]
        for ep in result["episodes"]:
            if ep.get("trajectory_id"):
                ep.update(library.annotation(root, ep["trajectory_id"]))
        return result

    @app.get("/api/runs/<key>")
    def details(key):
        return get_detail(key)

    @app.patch("/api/runs/<key>")
    def rename_report(key):
        data = request.get_json()
        if not isinstance(data, dict) or data.keys() != {"title"}:
            raise ValueError("请提供新的报告名称。")
        return reports.rename(root, key, data["title"])

    @app.delete("/api/runs/<key>")
    def trash_report(key):
        with video_lock:
            return reports.move_to_trash(root, key)

    @app.get("/api/trash")
    def discarded_reports():
        return jsonify(reports.list_trash(root))

    @app.post("/api/trash/<key>/restore")
    def restore_report(key):
        return reports.restore(root, key)

    @app.delete("/api/trash/<key>")
    def delete_report(key):
        return reports.purge(root, key)

    @app.get("/api/runs/<key>/artifact/<name>")
    def artifact(key, name):
        detail = read_run(root, key)
        folder = resolve_run(root, key)
        rel = detail.get("result", {}).get("artifacts", {}).get(name)
        if not rel:
            raise FileNotFoundError(name)
        path = (folder / rel).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise FileNotFoundError(name)
        return send_file(path, as_attachment=True)

    @app.post("/api/runs/<key>/stop")
    @stable_catalog
    def stop(key):
        return jobs.stop(root, key)

    @app.post("/api/runs/<key>/rerun")
    @stable_catalog
    def rerun(key):
        return jobs.rerun(root, key, request.get_json()), 202

    @app.get("/api/runs/<key>/csv")
    def csv_export(key):
        rows = get_detail(key)["episodes"]
        if "episode_id" in request.args:
            selected = set(request.args.getlist("episode_id"))
            if selected - {r["episode_id"] for r in rows}:
                raise ValueError("部分回合不属于这份报告。")
            rows = [r for r in rows if r["episode_id"] in selected]
        for field in ("task", "case", "seed", "status"):
            if value := request.args.get(field):
                rows = [r for r in rows if str(r.get(field)) == value]
        if request.args.get("favorite") == "1":
            rows = [r for r in rows if r.get("favorite")]
        out = StringIO(newline="")
        write_csv(out, rows, {r["episode_id"] for r in rows if r.get("replay")})
        return Response(b"\xef\xbb\xbf" + out.getvalue().encode("utf-8"), mimetype="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="episodes.csv"'})

    return app
