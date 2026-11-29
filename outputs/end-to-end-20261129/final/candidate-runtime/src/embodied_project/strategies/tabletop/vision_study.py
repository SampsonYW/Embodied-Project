"""Fit a frozen visual encoder on renderer masks and measure it on independent RGB frames."""
from contextlib import closing
import json

import cv2
import numpy as np

from embodied_project.data import open_dataset
from embodied_project.perception.board import align_front
from embodied_project.perception.cube import cube_mask, cube_pose
from embodied_project.perception.mobile_probe import BACKBONE_SHA256, FrozenProbe, fetch_backbone
from embodied_project.sim.labels import front_cube_labels
from embodied_project.workspace import write_json


def masks(image, probe):
    labels = probe.labels(image)
    return {"hsv": {c: cube_mask(image, c).astype(bool) for c in ("red", "green")},
            "mobilenet": {c: labels == i for i, c in enumerate(("red", "green"), start=1)}}


def center(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    m = cv2.moments(max(contours, key=cv2.contourArea))
    if m["m00"] < 35:
        return None
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def fit(context, options):
    cv2.setNumThreads(1)
    root = context.root
    net = fetch_backbone(root / "outputs/pretrained/mobilenetv2-7.onnx")
    probe = FrozenProbe(net)
    rng = np.random.default_rng(context.seed)
    train_seeds = rng.choice(10000, options["scenes"], replace=False).tolist()
    from hashlib import sha256
    annotations = root / "configs/perception/real-centres.json"
    context.record_metadata(annotations_sha256=sha256(annotations.read_bytes()).hexdigest(), device="cpu", backbone_sha256=BACKBONE_SHA256, train_seeds=train_seeds,
                            sim_test_seed_range=[15000, 15023], annotation="SAPIEN entity ID")
    rows = []
    with context.environment(cameras=True, on_demand=True) as env:
        def examples():
            for seed in train_seeds:
                if context.stop_requested():
                    raise InterruptedError("Vision fitting stopped")
                env.reset(seed=seed)
                image = env.render()
                truth = front_cube_labels(env)
                yield image, truth
                gain = rng.uniform(0.64, 1.30, (1, 1, 3)).astype(np.float32)
                yield np.clip(image * gain, 0, 255).astype(np.uint8), truth
        try:
            probe.fit(examples(), rng)
        except InterruptedError:
            return {}
        weights = context.directory / "vision-head.npz"
        probe.save(weights)
        for seed in range(15000, 15024):
            if context.stop_requested():
                return {"weights": weights}
            env.reset(seed=seed)
            rgb = env.render()
            truth = front_cube_labels(env)
            for method, output in masks(rgb, probe).items():
                for i, color in enumerate(("red", "green"), start=1):
                    expected, actual = truth == i, output[color]
                    union = np.count_nonzero(expected | actual)
                    rows.append(dict(source="sim", seed=seed, method=method, color=color,
                                     iou=np.count_nonzero(expected & actual) / union if union else None))
        # The flat board supplies an independent calibration target, and the renderer supplies
        # metric truth here only. The policy receives neither poses nor segmentation IDs.
        from embodied_project.sim.camera_effects import apply_mounts
        from embodied_project.rig import CUBE_HALF_SIZE_M
        camera = env.unwrapped.cameras["front"]
        nominal = camera.local_pose
        for name, mm, degrees in (("nominal", 0, 0), ("shift_left", 5, 1), ("shift_right", -5, -1)):
            camera.local_pose = nominal
            apply_mounts(env, {"front": {"translation_mm": [0, mm, 0], "rotation_deg": [0, degrees, 0]}})
            for seed in range(15000, 15024):
                if context.stop_requested():
                    return {"weights": weights}
                _, info = env.reset(seed=seed)
                rgb = env.render()
                registered, correlation = align_front(rgb)
                actual = info["task_metrics"]["red_position_m"][:2]
                errors = [float(1000 * np.linalg.norm(cube_pose(image, CUBE_HALF_SIZE_M)[0] - actual))
                          for image in (rgb, registered)]
                rows.append(dict(source="alignment", case=name, seed=seed, raw_mm=errors[0],
                                 aligned_mm=errors[1], accepted=correlation is not None))
    labels = json.loads(annotations.read_bytes())
    for task, episodes in labels["episodes"].items():
        data = open_dataset(root / "datasets/eai" / task, task=task)
        for ident, points in episodes.items():
            if context.stop_requested():
                return {"weights": weights}
            with closing(data.video_frames(int(ident), "front", start_frame=labels["frame"])) as frames:
                image = next(frames)
            _, board_fit = align_front(image)
            for method, output in masks(image, probe).items():
                for color, expected in points.items():
                    found = center(output[color])
                    error = None if found is None else float(np.linalg.norm(found - expected))
                    rows.append(dict(source="eai", task=task, episode=int(ident), method=method, color=color,
                                     error_px=error, board_correlation=board_fit, within_10px=error is not None and error <= 10))
    report = context.directory / "vision-metrics.json"
    write_json(report, rows)
    summary = {}
    for method in ("hsv", "mobilenet"):
        sim = [r["iou"] for r in rows if r["source"] == "sim" and r["method"] == method]
        real = [r for r in rows if r["source"] == "eai" and r["method"] == method]
        summary[method + "_mean_sim_iou"] = float(np.mean(sim))
        summary[method + "_real_within_10px"] = float(np.mean([r["within_10px"] for r in real]))
    context.report(1, **summary)
    return {"weights": weights, "per_object": report}
