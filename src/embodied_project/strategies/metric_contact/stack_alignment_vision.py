"""Causal RGB/joint readout for fine red-on-green Stack alignment."""
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.strategies.grasp_vision.model import GRID_HW
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.strategies.tabletop.prior import PAD
from .gripper_geometry import attachment_in_gripper


FORMAT = "stack_precision_alignment_rgb_q_v1"
READY_XY_M, READY_GAP_M = .0055, .003
COLORS = ("red", "green")
SOURCES = ("two_wrists", "attachment_green_wrist", "attachment_front_green",
           "red_wrist_front_green", "front_and_weak_height")
AUX_GROUPS = (("base residual XYZ", 3), ("world front XY difference", 2), ("world wrist XYZ difference", 3),
              ("front XY for both", 4), ("wrist XYZ for both", 6), ("wrist visibility", 2), ("q", 6),
              ("fixed red attachment", 3), ("attachment to cached green", 3), ("attachment to front green XY", 2),
              ("attachment flags", 3), ("green cache flags", 3), ("source one hot", len(SOURCES)),
              ("front and wrist per-color mask moments", 28))
AUX_SIZE = sum(n for _, n in AUX_GROUPS)
GRID_CHANNELS = 195 + len(COLORS)
SCHEMA = {"direction": "red minus green centers, XY in world metres",
          "gap": "lowest positive-Z coordinate of red minus highest positive-Z coordinate of green, metres",
          "ready": "norm(XY)<=0.0055 m and abs(gap)<=0.003 m",
          "vision": "frozen metric_contact_task_vision_v1 for Stack; raw native red/green semantic maps",
          "caches": "last visible red fixed-link offset at lift/transfer; last visible green world XYZ",
          "features": [[name, count] for name, count in AUX_GROUPS], "grid": [GRID_CHANNELS, *GRID_HW],
          "residual_m": [.02, .02, .015]}


class Inputs(NamedTuple):
    front: torch.Tensor
    wrist: torch.Tensor
    aux: torch.Tensor
    base: torch.Tensor


def spatial_encoder():
    return nn.Sequential(nn.Conv2d(GRID_CHANNELS, 24, 1), nn.GroupNorm(4, 24), nn.SiLU(),
                         nn.Conv2d(24, 12, 3, padding=1), nn.SiLU(), nn.Flatten(),
                         nn.Linear(12 * GRID_HW[0] * GRID_HW[1], 48), nn.LayerNorm(48), nn.SiLU())


class AlignmentHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.front, self.wrist = spatial_encoder(), spatial_encoder()
        self.fusion = nn.Sequential(nn.Linear(96 + AUX_SIZE, 128), nn.LayerNorm(128), nn.SiLU(),
                                    nn.Linear(128, 64), nn.SiLU())
        self.residual, self.readiness = nn.Linear(64, 3), nn.Linear(64, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.register_buffer("residual_m", torch.tensor(SCHEMA["residual_m"]))

    def forward(self, inputs):
        merged = torch.cat((self.front(inputs.front.float()), self.wrist(inputs.wrist.float()), inputs.aux), dim=1)
        hidden = self.fusion(merged)
        return inputs.base + self.residual(hidden) * self.residual_m, self.readiness(hidden)[:, 0]


@dataclass
class AlignmentObservation:
    delta_xy_m: np.ndarray
    gap_m: float
    ready_prob: float
    red_visible_prob: float
    green_visible_prob: float
    attachment_local_m: np.ndarray
    attachment_valid: bool
    attachment_age: int
    source: str
    metrics: dict
    gap_confidence: float
    attachment_confidence: float
    green_reference_age: int
    base_delta_xy_m: np.ndarray
    base_gap_m: float
    learned: bool = False

    def as_array(self):
        """SI units; age in control ticks (-1 when absent), with schema independent of the optional head."""
        return np.asarray([*self.delta_xy_m, self.gap_m, self.ready_prob, self.red_visible_prob,
                           self.green_visible_prob, self.gap_confidence, *self.attachment_local_m,
                           float(self.attachment_valid), self.attachment_age], dtype=np.float32)


class StackAlignmentObserver:
    def __init__(self, sensor, alignment_checkpoint=None):
        if sensor.task != "stack" or tuple(sensor.colors) != COLORS or sensor.legacy_lift:
            raise ValueError("Fine Stack alignment requires the frozen two-color Stack visual checkpoint")
        self.sensor, self.device = sensor, sensor.device
        self.head, self.head_split_seeds, self.rgb_residual = None, None, None
        if alignment_checkpoint is not None:
            path = Path(alignment_checkpoint)
            if not path.is_absolute():
                path = sensor.root / path
            record = torch.load(path, map_location="cpu", weights_only=True)
            if (record.get("format") not in (FORMAT,"stack_precision_alignment_rgb_residual_v1") or record.get("schema") != SCHEMA
                    or record.get("vision_sha256") != sensor.checkpoint_sha256):
                raise ValueError("Stack fine alignment geometry or frozen base vision SHA256 mismatch")
            if record["format"] != FORMAT:
                from .stack_alignment_rgb import restore
                self.rgb_residual = restore(record,self.device)
            self.head = AlignmentHead()
            self.head.load_state_dict(record["network"])
            self.head.requires_grad_(False).to(self.device).eval()
            self.head_split_seeds = record["split_seeds"]
        self.reset()

    def reset(self):
        self.red_attachment = self.green_world = None
        self.red_at = self.green_at = self.clock = -1
        self.phase = self.tick = None
        self.red_conf = self.green_conf = 0.
        self.latest_metrics = None

    def _time(self, phase, tick, step):
        if step is not None:
            now = int(step)
            if now < self.clock:
                raise ValueError("Stack visual observations must arrive in causal order; reset for each episode")
        else:
            advance = max(0, tick - self.tick) if phase == self.phase else 1
            now = self.clock + advance
        self.phase, self.tick, self.clock = phase, tick, now

    def _geometry(self, metrics, q, phase, tick, step, mask_stats):
        self._time(int(phase), int(tick), step)
        self.latest_metrics = metrics
        rxy, rrel, rp = metrics["red"]
        gxy, grel, gp = metrics["green"]
        tf = kinematics("right").gripper(q)
        rotation, translation = tf[:3, :3], tf[:3, 3]
        attach_now, green_now = attachment_in_gripper(np.stack((rrel, grel)), np.repeat(q[5], 2))
        red_xyz, green_xyz = translation + rotation @ attach_now, translation + rotation @ green_now
        if phase in (3, 4) and rp >= .5:
            self.red_attachment, self.red_at, self.red_conf = attach_now.copy(), self.clock, rp
        if gp >= .5:
            self.green_world, self.green_at, self.green_conf = green_xyz.copy(), self.clock, gp
        red_ok, green_ok = self.red_attachment is not None, self.green_world is not None
        local = self.red_attachment if red_ok else PAD
        red_age, green_age = self.clock - self.red_at if red_ok else -1, self.clock - self.green_at if green_ok else -1
        attached = translation + rotation @ local
        green_reference = self.green_world if green_ok else np.r_[gxy, CUBE_HALF_SIZE_M]
        anchored = attached - green_reference
        anchor_front = attached[:2] - gxy
        direct = rotation @ (rrel - grel)
        front_diff = rxy - gxy
        if min(rp, gp) >= .5:
            center_delta, confidence, source = direct, min(rp, gp), SOURCES[0]
        elif red_ok and gp >= .5:
            center_delta, confidence, source = attached - green_xyz, min(self.red_conf, gp), SOURCES[1]
        elif red_ok:
            center_delta = np.r_[anchor_front, anchored[2]]
            confidence, source = min(self.red_conf, self.green_conf) if green_ok else 0., SOURCES[2]
        elif rp >= .5:
            center_delta = np.r_[red_xyz[:2] - gxy, red_xyz[2] - green_reference[2]]
            confidence, source = min(rp, self.green_conf) if green_ok else 0., SOURCES[3]
        else:
            center_delta, confidence, source = np.r_[front_diff, direct[2]], min(rp, gp), SOURCES[4]
        base = np.asarray(center_delta, np.float32).copy()
        base[2] -= 2 * CUBE_HALF_SIZE_M
        ready = float(confidence if np.linalg.norm(base[:2]) <= READY_XY_M and abs(base[2]) <= READY_GAP_M else 0.)
        # Tick and phase only govern causal cache updates. They are not inputs to the learned readout.
        aux = np.concatenate((base/.04, front_diff/.08, direct/.08,
              (np.r_[rxy, gxy] - [.22, -.18, .22, -.18])/.12, np.r_[rrel, grel]/.12, [rp, gp], q/np.pi,
              local/.12, anchored/.08, anchor_front/.08,
              [float(red_ok), self.red_conf, min(red_age, 120)/120.],
              [float(green_ok), self.green_conf, min(green_age, 120)/120.],
              np.eye(len(SOURCES))[SOURCES.index(source)], mask_stats)).astype(np.float32)
        if aux.shape != (AUX_SIZE,) or not np.isfinite(aux).all():
            raise ValueError("Invalid fine alignment image/joint features")
        observation = AlignmentObservation(base[:2].copy(), float(base[2]), ready, rp, gp, local.copy(),
            red_ok, red_age, source, metrics, float(confidence), self.red_conf, green_age, base[:2].copy(), float(base[2]))
        return np.clip(aux, -8., 8.), base, observation

    @torch.inference_mode()
    def prepare_batch(self, fronts, wrists, joints, phases, ticks, steps=None):
        """Chronological exposures from one scene, processed with the same cache as online control."""
        n = len(fronts)
        q = np.asarray(joints, np.float32)
        if (n == 0 or len(wrists) != n or q.shape != (n, 6) or len(phases) != n or len(ticks) != n
                or not np.isfinite(q).all() or (steps is not None and len(steps) != n)):
            raise ValueError("Expected matching Stack RGB, measured q and phase/tick observations")
        front = self.sensor.encode_views(fronts)
        wrist = self.sensor.encode_views(wrists)
        # The frozen alignment head was fitted on its native detector features. Its inputs and
        # causal caches retain that calibration; the policy gets the selected front's own readings.
        xy = {c: v.cpu().numpy() for c, v in self.sensor.front_encoded(front, COLORS).items()}
        policy_xy = (self.sensor.front_xy_batch(fronts, COLORS, encoded=front)
                     if getattr(self.sensor, "selected_front", None) is not None else xy)
        positions = {c: (v.cpu().numpy(), p.cpu().numpy()) for c, (v, p) in
                     self.sensor.wrist_encoded(wrist, q, "right").items()}
        mask_stats = torch.cat((front.moments.flatten(1), wrist.moments.flatten(1)), 1).cpu().numpy()
        aux, base, observations = [], [], []
        for i in range(n):
            metrics = {c: (xy[c][i].copy(), positions[c][0][i].copy(), float(positions[c][1][i])) for c in COLORS}
            extra, nominal, record = self._geometry(metrics, q[i], phases[i], ticks[i],
                                                    None if steps is None else steps[i], mask_stats[i])
            if policy_xy is not xy:
                record.metrics = {c: (policy_xy[c][i], *metrics[c][1:]) for c in COLORS}
                self.latest_metrics = record.metrics
            aux.append(extra)
            base.append(nominal)
            observations.append(record)
        visual = tuple(torch.cat((view.context, view.masks), 1) for view in (front, wrist))
        return Inputs(*visual, torch.as_tensor(np.stack(aux), device=self.device),
                      torch.as_tensor(np.stack(base), device=self.device)), observations

    @torch.inference_mode()
    def observe(self, front_rgb_HWC, wrist_rgb_HWC, q_rad6, phase, tick, step=None):
        inputs, observations = self.prepare_batch(np.asarray(front_rgb_HWC)[None], np.asarray(wrist_rgb_HWC)[None],
            np.asarray(q_rad6)[None], [phase], [tick], None if step is None else [step])
        out = observations[0]
        if self.head is not None:
            prediction, logit = self.head(inputs)
            if self.rgb_residual is not None:
                prediction,logit=self.rgb_residual.exposure(front_rgb_HWC,wrist_rgb_HWC,q_rad6,prediction,logit)
            xyz = prediction[0].cpu().numpy()
            out.delta_xy_m, out.gap_m = xyz[:2].copy(), float(xyz[2])
            out.ready_prob, out.learned = float(logit[0].sigmoid()), True
        return out
