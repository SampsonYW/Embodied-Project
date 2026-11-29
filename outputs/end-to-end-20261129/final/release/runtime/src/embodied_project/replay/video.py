"""Export synchronized RGB streams as a demonstration video for the course report."""
from contextlib import ExitStack, closing
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image, ImageDraw


def write_video(destination, cameras, samples, fps, label):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    clock = Fraction(1, 90000)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        draft = Path(temporary) / "episode.mp4"
        with av.open(str(draft), mode="w", options={"movflags": "+faststart"}) as output:
            stream = output.add_stream("libx264", rate=Fraction(str(fps)).limit_denominator(1000))
            stream.pix_fmt = "yuv420p"
            for count, (time_s, images) in enumerate(samples, start=1):
                views = [im if isinstance(im, Image.Image) else Image.fromarray(im) for im in images]
                width = sum(im.width for im in views)
                height = max(im.height for im in views) + 30
                canvas = Image.new("RGB", (width + width % 2, height + height % 2), "#142b30")
                draw = ImageDraw.Draw(canvas)
                x = 0
                for name, im in zip(cameras, views, strict=True):
                    canvas.paste(im, (x, 30))
                    draw.text((x + 10, 8), f"{label}   {name}   {count-1}   {time_s:.3f} s", fill="white")
                    x += im.width
                if count == 1:
                    stream.width, stream.height = canvas.size
                    initial_time = time_s
                frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
                frame.pts = round((time_s - initial_time) / clock)
                frame.time_base = clock
                for packet in stream.encode(frame):
                    output.mux(packet)
            if not count:
                raise ValueError("No camera frames available for video export")
            for packet in stream.encode():
                output.mux(packet)
        draft.replace(destination)
    return count


def export_demonstration(data, episode, destination):
    cameras = data.layout.cameras
    times, _, _ = data.read_joints(episode)
    with ExitStack() as stack:
        streams = [stack.enter_context(closing(data.video_frames(episode, c))) for c in cameras]
        samples = zip(times, zip(*streams, strict=True), strict=True)
        return write_video(destination, cameras, samples, data.fps, f"{data.layout.task} {episode}")


def export_replay(replay, destination):
    def samples():
        for step in replay.steps:
            frame = replay.read(step)
            yield frame.time_s, [frame.images[c] for c in replay.cameras]
    return write_video(destination, replay.cameras, samples(), replay.fps, "SO-101")
