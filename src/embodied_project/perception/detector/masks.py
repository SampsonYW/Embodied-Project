"""Read native object silhouettes from the frozen image detector."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.policy.contract import IMAGE_HW
from embodied_project.perception.detector.features import OBJECTS




class LearnedMasks:
    def __init__(self, detector):
        self.detector = detector

    @torch.inference_mode()
    def __call__(self, image):
        small = cv2.resize(image, IMAGE_HW[::-1], interpolation=cv2.INTER_AREA)
        rgb = torch.from_numpy(np.ascontiguousarray(small.transpose(2, 0, 1))).unsqueeze(0)
        logits = self.detector(rgb.to(self.detector.mean.device))
        logits = F.interpolate(logits, size=image.shape[:2], mode="bilinear", align_corners=False)
        score, ids = logits.softmax(1).max(1)
        ids = ids.masked_fill(score < .5, 0)[0].cpu().numpy()
        return {name: (ids == i+1).astype(np.uint8) for i, name in enumerate(OBJECTS)}
