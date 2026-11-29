"""Align front RGB to the surveyed tabletop tape before estimating metric object poses."""
from functools import lru_cache

import cv2
import numpy as np

from embodied_project.rig import TAPE
from .camera_model import front_pixels_on_plane


@lru_cache(maxsize=4)
def tape_template(width, height):
    y, x = np.indices((height, width))
    points = front_pixels_on_plane(np.column_stack((x.ravel(), y.ravel())), 0., width, height)
    x, y = points[:, 0], points[:, 1]
    tape = np.zeros(len(x), dtype=bool)
    for xmin, xmax, ymin, ymax in TAPE:
        tape |= (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    tape = tape.reshape(height, width).astype(np.uint8)
    area = cv2.dilate(tape, np.ones((25, 25), np.uint8))
    return tape, area


def align_front(image):
    """Estimate an affine warp at half scale. Reject poor fits to the physical tape."""
    height, width = image.shape[:2]
    small = cv2.resize(image, (width//2, height//2), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    target, area = tape_template(w, h)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    brightness = hsv[..., 2]
    cutoff, _ = cv2.threshold(brightness[area.astype(bool)], 0, 255, cv2.THRESH_OTSU)
    dark = ((brightness <= cutoff) & (hsv[..., 1] < 110)).astype(np.uint8)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5)
    try:
        correlation, warp = cv2.findTransformECC(target.astype(np.float32), dark.astype(np.float32),
                                                 warp, cv2.MOTION_AFFINE, criteria, area, 5)
    except cv2.error:
        return image, None
    if (correlation < 0.65 or np.linalg.norm(warp[:, :2] - np.eye(2)) > 0.14
            or np.max(np.abs(warp[:, 2])) > 0.10 * w):
        return image, None
    warp[:, 2] *= [width / w, height / h]
    adjusted = cv2.warpAffine(image, warp, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    return adjusted, float(correlation)
