"""Calibrated-board and cube-silhouette implementation of the planar pose interface."""
import numpy as np

from embodied_project.rig import CUBE_HALF_SIZE_M
from .board import align_front
from .cube import cube_mask, cube_pose
from .estimators import EstimatorSpec, PlanarPose


class OutlineEstimator:
    cameras = ("front",)

    def __init__(self, masks=None):
        self.masks = masks

    def estimate(self, observation, objects, diagnostics):
        image, correlation = align_front(observation["images"]["front"])
        diagnostics.update(board_aligned=correlation is not None, board_correlation=correlation)
        segment = cube_mask
        if self.masks is not None:
            masks = self.masks(image)
            def segment(_, color):
                return masks[color]
        result = {}
        for name in objects:
            xy, heading, score = cube_pose(image, CUBE_HALF_SIZE_M, color=name, segment=segment)
            diagnostics[name + "_outline_iou"] = float(score)
            diagnostics[name + "_xy_m"] = [float(v) for v in xy]
            diagnostics[name + "_heading_deg"] = float(heading)
            if score < 0.48:
                raise ValueError(f"Incomplete {name} silhouette")
            result[name] = PlanarPose(np.asarray(xy), float(np.deg2rad(heading)))
        return result


DIAGNOSTICS = {
    "board_aligned": {"label": "工作台已对齐"},
    "board_correlation": {"label": "工作台对齐相关度"},
}
for color, label in (("red", "红块"), ("green", "绿块")):
    DIAGNOSTICS.update({
        color + "_xy_m": {"label": label + "估计位置", "unit": "m", "description": "视觉估计器输出的桌面 X、Y 坐标。"},
        color + "_heading_deg": {"label": label + "估计朝向", "unit": "°", "description": "视觉估计器输出的桌面内转角。"},
        color + "_outline_iou": {"label": label + "轮廓重合度"},
    })

spec = EstimatorSpec("outline", OutlineEstimator, "前视轮廓拟合",
                     "用桌面胶带校正前视图像，再用已知边长的方块投影拟合轮廓，估计桌面位置和朝向。", DIAGNOSTICS)
