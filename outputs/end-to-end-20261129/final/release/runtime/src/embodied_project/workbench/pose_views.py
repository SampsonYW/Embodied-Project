"""Serve random-access camera views on a single native renderer thread."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from embodied_project.data.trajectory import Trajectory
from embodied_project.replay.video import write_video


_renderer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pose-view")
_scenes = OrderedDict()


def _scene(path):
    from embodied_project.sim.pose_replay import PoseReplay

    stat = path.stat()
    revision = (path, stat.st_ino, stat.st_mtime_ns)
    if revision in _scenes:
        _scenes.move_to_end(revision)
        return _scenes[revision]
    scene = PoseReplay(Trajectory.load(path))
    _scenes[revision] = scene
    if len(_scenes) > 2:  # A comparison keeps both episodes ready to seek.
        _, previous = _scenes.popitem(last=False)
        previous.close()
    return scene


def _images(path, index, cameras):
    scene = _scene(path)
    if any(camera not in scene.cameras for camera in cameras):
        raise FileNotFoundError("该回合没有这个相机视角")
    scene.seek(index)
    return scene.camera_images(cameras)


def _orbit(path, index, azimuth, elevation, zoom):
    scene = _scene(path)
    scene.seek(index)
    return scene.collision.orbit_frame(azimuth, elevation, zoom)


def _geometry(path, index):
    scene = _scene(path)
    if index is None:
        return scene.collision.geometry
    scene.seek(index)
    return scene.collision.poses()


def geometry(path, index=None):
    return _renderer.submit(_geometry, path, index).result()


def frame(path, index, camera, azimuth, elevation, zoom):
    if camera == "orbit":
        return _renderer.submit(_orbit, path, index, azimuth, elevation, zoom).result()
    rgb, = _renderer.submit(_images, path, index, (camera,)).result()
    return Image.fromarray(rgb)


def export(path, destination, trace, cameras):
    def samples():
        for i, time_s in enumerate(trace.times):
            yield time_s, _renderer.submit(_images, path, i, cameras).result()
    return write_video(destination, cameras, samples(), trace.metadata["fps"], trace.metadata["task"])
