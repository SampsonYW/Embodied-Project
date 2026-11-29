"""Estimate a tabletop cube center and heading from its red silhouette."""
import cv2
import numpy as np

from .estimators import CubeEstimate
from .camera_model import front_camera_matrix, front_pixels_on_plane


def cube_mask(image, color):
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    if color == "red":
        chroma = (hue < 12) | (hue > 168)
    elif color == "green":
        chroma = (hue >= 34) & (hue <= 96)
    else:
        raise ValueError(f"Unknown cube color {color}")
    return (chroma & (saturation > 90) & (value > 55)).astype(np.uint8)


def cube_pose(image, half, *, wrist_pose=None, wrist_fov_deg=50, color="red", segment=cube_mask):
    """Fit a physical cube to the silhouette supplied by an independent RGB segmenter."""
    mask = segment(image, color)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError(f"No {color} cube in the camera frame")
    pixels = max(contours, key=cv2.contourArea).reshape(-1, 2)
    height, width = image.shape[:2]
    if len(pixels) < 3 or cv2.contourArea(pixels) < 35:
        raise ValueError("Red cube is too small to localize")
    if wrist_pose is None:
        camera = front_camera_matrix()[:3, 3]
        points = front_pixels_on_plane(pixels, 2 * half, width, height)
    else:
        if np.any(pixels <= 1) or np.any(pixels >= [width - 2, height - 2]):
            raise ValueError("Cube silhouette is truncated in the wrist image")
        camera = wrist_pose[:3, 3]
        focal = height / (2 * np.tan(np.deg2rad(wrist_fov_deg) / 2))
        rays = np.column_stack((np.ones(len(pixels)), (width/2-pixels[:, 0])/focal,
                                (height/2-pixels[:, 1])/focal)) @ wrist_pose[:3, :3].T
        if camera[2] <= 2 * half or np.any(rays[:, 2] >= -0.05):
            raise ValueError("Wrist rays do not intersect the tabletop")
        points = camera + rays * ((2 * half - camera[2]) / rays[:, 2:3])
    # OpenCV polygon clipping uses absolute tolerances. Work in local mm:
    # a 30 mm face represented in metres can otherwise yield intersection > union.
    origin = points[:, :2].mean(axis=0)
    observed = cv2.convexHull(((points[:, :2] - origin) * 1000).astype(np.float32))
    area = cv2.contourArea(observed)
    if area < 1:
        raise ValueError("Degenerate cube outline")

    def centroid(hull):
        m = cv2.moments(hull)
        return np.array([m["m10"], m["m01"]]) / m["m00"]

    # The silhouette includes side faces. Project all eight physical corners
    # onto the same top plane as the image rays before matching their outlines.
    lower_scale = (camera[2] - 2 * half) / camera[2]
    camera_xy = (camera[:2] - origin) * 1000
    target = centroid(observed)
    corners = half * 1000 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    best = None
    for yaw in range(-45, 45):
        a = np.deg2rad(yaw)
        local = corners @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
        xy = target.copy()
        for _ in range(4):
            top = local + xy
            lower = camera_xy + lower_scale * (top - camera_xy)
            model = cv2.convexHull(np.vstack((top, lower)).astype(np.float32))
            delta = target - centroid(model)
            xy += delta
        intersection, _ = cv2.intersectConvexConvex(model, observed)
        model_area = cv2.contourArea(model)
        if not 0 <= intersection <= min(area, model_area) + 0.001:
            continue
        iou = min(1., intersection / (area + model_area - intersection))
        if best is None or iou > best[2]:
            best = ((origin + xy / 1000).tolist(), yaw, iou)
    if best is None:
        raise ValueError("Unable to fit a valid cube footprint")
    return best

def estimate_from_camera(observation, view, wrist_pose, half):
    xy, heading, score = cube_pose(observation["images"][view], half, wrist_pose=wrist_pose)
    return CubeEstimate(tuple(xy), heading, view, score)
