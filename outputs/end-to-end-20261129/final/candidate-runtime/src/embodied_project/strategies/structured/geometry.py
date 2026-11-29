"""The observation exchanged by perception, imitation, and physics rollouts."""
import cv2
import numpy as np

OBJECTS = ("red", "green")
FIELDS = ("center_x", "center_y", "width", "height", "cos_4theta", "sin_4theta", "confidence")
SCHEMA = {"version": 1, "objects": list(OBJECTS), "fields": list(FIELDS),
          "coordinates": "center xy in [-1,1], axis-aligned extents in image fractions, invisible all zero"}


def describe(labels, confidence=None):
    """Measure the largest visible component of each cube, identically for either sensor."""
    height, width = labels.shape
    slots = np.zeros((len(OBJECTS), len(FIELDS)), dtype=np.float32)
    for index in range(len(OBJECTS)):
        mask = (labels == index + 1).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        moments = cv2.moments(contour)
        if moments["m00"] < 2:
            continue
        x = moments["m10"] / moments["m00"]
        y = moments["m01"] / moments["m00"]
        _, _, box_w, box_h = cv2.boundingRect(contour)
        angle = 4 * np.deg2rad(cv2.minAreaRect(contour)[2])
        score = 1.
        if confidence is not None:
            component = cv2.drawContours(np.zeros_like(mask), [contour], 0, 1, cv2.FILLED)
            score = confidence[(component & mask).astype(bool)].mean()
        slots[index] = (2*x/(width-1)-1, 2*y/(height-1)-1, box_w/width, box_h/height,
                        np.cos(angle), np.sin(angle), score)
    return slots
