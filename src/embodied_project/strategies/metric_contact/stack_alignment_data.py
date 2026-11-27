"""Training-only synchronized labels for the fine Stack alignment sensor."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.strategies.control.contract import IMAGE_HW, rgb_views
from .gripper_geometry import PAD_POINTS


FORMAT = "stack_fine_alignment_supervision_v1"
READY_XY_M, READY_GAP_M = .0055, .003


def geometry_labels(sim):
    red, green = (obj.get_pose().to_transformation_matrix() for obj in (sim.red_cube, sim.green_cube))
    half = float(sim.task_config.cube_half_size_m)
    red_extent = half * np.abs(red[2, :3]).sum()
    green_extent = half * np.abs(green[2, :3]).sum()
    xy = red[:2, 3] - green[:2, 3]
    gap = red[2, 3] - red_extent - (green[2, 3] + green_extent)
    ready = np.linalg.norm(xy) <= READY_XY_M and abs(gap) <= READY_GAP_M
    return np.array([*xy, gap], np.float32), np.uint8(ready)


class AlignmentRecorder:
    def __init__(self, seed, split, roll_in="oracle", strength=None):
        if split not in ("training", "validation", "blind"):
            raise ValueError("Use a named, independent alignment layout split")
        self.seed, self.split, self.roll_in = int(seed), split, str(roll_in)
        self.strength = (0., .55, 1.)[self.seed % 3] if strength is None else float(strength)
        self.rows = []
        self.pads = None

    def capture(self, sim, state, front_rgb_HWC, wrist_rgb_HWC, phase, tick, *, step=None):
        phase, tick = int(phase), int(tick)
        if phase not in (2, 3, 4, 5, 6, 7, 8):
            return
        if self.pads is None:
            self.pads = {link.entity for link in sim.robots["right"].articulation.links if link.name in PAD_POINTS}
            if len(self.pads) != 2:
                raise ValueError("The Stack physical labeler needs both finger pads")
        held, support = set(), False
        for contact in sim.scene.get_contacts():
            if not any(np.linalg.norm(point.impulse) > 1e-8 for point in contact.points):
                continue
            a, b = (body.entity for body in contact.bodies)
            other = b if a == sim.red_cube else a if b == sim.red_cube else None
            if other in self.pads:
                held.add(other)
            if other == sim.green_cube:
                support = True
        front, wrist = rgb_views(("front", "wrist"), {"front": front_rgb_HWC, "wrist": wrist_rgb_HWC})
        q = np.asarray(state["joint_position"][ARM_INDEX["right"]], np.float32).copy()
        target, ready = geometry_labels(sim)
        if step is None:
            if self.rows and phase == self.rows[-1]["phase"]:
                step = self.rows[-1]["step"] + max(1, tick - self.rows[-1]["tick"])
            else:
                step = self.rows[-1]["step"] + 1 if self.rows else 0
        if self.rows and step <= self.rows[-1]["step"]:
            raise ValueError("Capture each physical observation once and in chronological order")
        self.rows.append(dict(front=front, wrist=wrist, q=q, phase=np.int8(phase), tick=np.int32(tick),
                              step=np.int32(step), target=target, ready=ready, fingers=np.uint8(len(held)),
                              red_green_contact=np.uint8(support)))

    def save(self, filename, *, success=None):
        from embodied_project.strategies.grasp_vision.collect import write_shard
        path = Path(filename)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            with np.load(path, allow_pickle=False) as previous:
                if (str(previous["format"].item()) != FORMAT or int(previous["scene_seed"]) != self.seed
                        or str(previous["split"].item()) != self.split or str(previous["roll_in"].item()) != self.roll_in):
                    raise ValueError(f"Existing alignment shard belongs to a different layout or roll-in: {path}")
            return path
        if self.rows:
            arrays = {k: np.stack([r[k] for r in self.rows]) for k in self.rows[0]}
        else:
            # Keep completely failed prefixes in episode denominators. They contribute no training loss.
            specs = {"front": ((3, *IMAGE_HW), np.uint8), "wrist": ((3, *IMAGE_HW), np.uint8),
                     "q": ((6,), np.float32), "target": ((3,), np.float32), "phase": ((), np.int8),
                     "tick": ((), np.int32), "step": ((), np.int32), "ready": ((), np.uint8),
                     "fingers": ((), np.uint8), "red_green_contact": ((), np.uint8)}
            arrays = {k: np.empty((0, *shape), dtype) for k, (shape, dtype) in specs.items()}
        arrays.update(format=FORMAT, split=self.split, scene_seed=np.int64(self.seed), roll_in=self.roll_in,
                      strength=np.float32(self.strength), success=np.int8(-1 if success is None else int(success)))
        write_shard(path, arrays, True)
        return path


def coverage(paths, expected_split):
    """Read only the small geometry/receipt members, including entirely failed prefixes."""
    counts = Counter()
    acquisition = Counter()
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            if str(f["format"].item()) != FORMAT or str(f["split"].item()) != expected_split:
                raise ValueError(f"Wrong Stack alignment format or split in {path}")
            phase, target, ready, fingers = f["phase"], f["target"], f["ready"].astype(bool), f["fingers"]
            success = int(f["success"])
            acquisition[str(f["roll_in"].item())] += 1
        proper = (np.linalg.norm(target[:, :2], axis=1) <= READY_XY_M) & (np.abs(target[:, 2]) <= READY_GAP_M)
        # Float32 storage may round an exact tolerance boundary by a few nanometres.
        disagreement = proper != ready
        boundary = np.isclose(np.linalg.norm(target[:, :2], axis=1), READY_XY_M, atol=2e-8, rtol=0) | np.isclose(
            np.abs(target[:, 2]), READY_GAP_M, atol=2e-8, rtol=0)
        if (disagreement & ~boundary).any():
            raise ValueError(f"Geometry and readiness label disagree away from a tolerance boundary in {path}")
        fine = phase == 6
        near = (np.linalg.norm(target[:, :2], axis=1) <= .03) & (np.abs(target[:, 2]) <= .02)
        yes, no = fine & ready, fine & near & ~ready
        counts["attempted_scenes"] += 1
        counts["successful_episodes"] += int(success == 1)
        counts["failed_episodes"] += int(success == 0)
        counts["fine_scenes"] += int(fine.any())
        counts["frames"] += len(phase)
        counts["fine_ticks"] += int(fine.sum())
        counts["fine_near_frames"] += int((fine & near).sum())
        counts["fine_ready_frames"] += int(yes.sum())
        counts["fine_ready_scenes"] += int(yes.any())
        counts["fine_negative_near_scenes"] += int(no.any())
        counts["fine_mixed_readiness_scenes"] += int(yes.any() and no.any())
        counts["fine_two_pad_ready_scenes"] += int((yes & (fingers == 2)).any())
    return {**counts, "roll_in_scenes": dict(acquisition)}


def main():
    p = argparse.ArgumentParser(description="Inspect published alignment scene coverage without reading the RGB images")
    p.add_argument("--data", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps({s: coverage(sorted((args.data/s).glob("*.npz")), s)
                      for s in ("training", "validation")}), flush=True)


if __name__ == "__main__":
    main()
