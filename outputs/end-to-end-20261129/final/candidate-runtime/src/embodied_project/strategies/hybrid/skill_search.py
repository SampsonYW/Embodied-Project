"""Four reference-calibrated contact adjustments and matched episodic policy search."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from embodied_project.controllers.demonstrations import DEMOS
from embodied_project.conventions import ARM_INDEX
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.strategies.tabletop.policy import TOOLS
from embodied_project.strategies.tabletop.prior import PAD
from .movement import FEATURES, PHASES, SHAPE
from .policy import LIMITS_RAD


AXES = ("radial", "tangential", "vertical", "jaw")


def _point(model, q, tool):
    pose = model.gripper(q)
    return pose[:3, 3] + pose[:3, :3] @ tool


def _references(task, phase):
    for arm in (("right", "left") if task == "sort" else ("right",)):
        motor = kinematics(arm)
        phases = [r for r in DEMOS[task].phases if r[0] == ARM_INDEX[arm]]
        q = np.clip(np.asarray(phases[phase][2]), *motor.limits)
        tool = PAD if task == "stack" else np.array(TOOLS[task][int(q[-1] < .4)])
        point = _point(motor, q, tool)
        shoulder = (motor.base @ motor.origins[0])[:3, 3]
        radial = point[:2] - shoulder[:2]
        x, y = radial / np.linalg.norm(radial)
        frame = np.array([[x, y, 0.], [-y, x, 0.], [0., 0., 1.]])
        yield arm, motor, q, tool, frame


def _peak_offsets(task, phase, distance_m):
    # Preserve the demonstrated approach pitch and compensate shoulder pan with roll.
    modes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, -1], [1, 0, 0], [0, 0, 0]])
    refs = list(_references(task, phase))
    jacobians = []
    for _, motor, q, tool, frame in refs:
        jac = np.column_stack([
            (_point(motor, q + dq*.0001, tool) - _point(motor, q - dq*.0001, tool)) / .0002
            for dq in modes.T
        ])
        jacobians.append(frame @ jac)
    # The deployed representation shares coefficients between Sort arms. Fit them jointly
    # in each arm's radial/tangential frame and record both attained displacements.
    target = np.tile(np.eye(3)*distance_m, (len(refs), 1))
    joint = modes @ np.linalg.lstsq(np.vstack(jacobians), target, rcond=1e-3)[0]
    joint /= np.maximum(1., np.max(np.abs(joint)/(.80*LIMITS_RAD[:, None]), axis=0))
    return joint.T, refs


@dataclass(frozen=True)
class PhysicalAxes:
    deltas: np.ndarray
    calibration: dict


@lru_cache(maxsize=24)
def physical_axes(task, skill, cartesian_step_m=.003, jaw_step_rad=.045):
    """Build a fixed four-dimensional subspace of the deployed residual coefficients."""
    if (skill not in ("pick", "place") or task not in ("lift", "stack", "sort")
            or (task == "lift" and skill == "place")):
        raise ValueError(f"No contact skill {skill} for {task}")
    if not (0 < cartesian_step_m <= .02 and 0 < jaw_step_rad <= float(LIMITS_RAD[-1])):
        raise ValueError("Physical contact search requires positive bounded Cartesian and jaw steps")
    result = np.zeros((len(AXES), *SHAPE), dtype=np.float32)
    calibration = {name: {} for name in AXES}
    bias, t, bump = (FEATURES.index(f) for f in ("intercept", "progress", "midpoint"))
    phases = (1, 2, 3) if skill == "pick" else (5, 6)
    for phase in phases:
        # Lift and release corrections peak at entry, at the preceding close/lower waypoint.
        ref_phase = {3: 2, 6: 5}.get(phase, phase)
        joint, refs = _peak_offsets(task, ref_phase, cartesian_step_m)
        local = PHASES.index(phase)
        for axis, name in enumerate(AXES):
            dq = np.zeros(6)
            if name == "jaw":
                if phase in (1, 5):
                    continue
                dq[-1] = jaw_step_rad
            else:
                dq = joint[axis]
            offset = dq / LIMITS_RAD
            if phase in (1, 5) or (name == "jaw" and phase == 2):
                result[axis, local, :, t] = offset
            elif phase == 2:
                result[axis, local, :, bias] = offset
            elif name == "jaw" and phase == 6:
                # Shift opening during release, preserving its start and end commands.
                result[axis, local, :, bump] = offset
            else:
                result[axis, local, :, bias] = offset
                result[axis, local, :, t] = -offset
            for arm, motor, q, tool, frame in refs:
                physical = {}
                for sign in (-1, 1):
                    adjusted = np.clip(q + sign*dq, *motor.limits)
                    shift = frame @ (_point(motor, adjusted, tool) - _point(motor, q, tool))
                    physical[str(sign)] = dict(tip_rtz_mm=(1000*shift).tolist(),
                                               jaw_rad=float(adjusted[-1]-q[-1]))
                calibration[name][f"{arm}:{phase}"] = physical
    result.flags.writeable = False
    return PhysicalAxes(result, calibration)


def poll_directions(basis, count, rng):
    """Poll one signed pair per axis before drawing extra combinations, if requested."""
    vectors = list(np.eye(len(AXES))[rng.permutation(len(AXES))[:count]])
    while len(vectors) < count:
        mix = rng.normal(size=len(AXES))
        vectors.append(mix / np.linalg.norm(mix))
    vectors = np.stack(vectors)
    return vectors, np.tensordot(vectors, basis.deltas, axes=1).astype(np.float32)


def select_probe(pairs_by_direction, possible_pairs):
    """Rank signed, physically sampled probes by total paired gain per scheduled arm/layout."""
    if possible_pairs < 1:
        raise ValueError("Expected at least one scheduled arm/layout pair")
    stats = []
    for pairs in pairs_by_direction:
        values = np.array(pairs, dtype=float).reshape(-1, 2)
        if len(values) > possible_pairs or not np.isfinite(values).all():
            raise ValueError("Invalid matched direction returns")
        gains = values[:, 0] - values[:, 1]
        stats.append(dict(matched=len(gains), plus_mean=float(values[:, 0].mean()) if len(gains) else None,
                          minus_mean=float(values[:, 1].mean()) if len(gains) else None,
                          nonzero_pairs=int(np.count_nonzero(np.abs(gains)>1e-8)),
                          paired_gain=float(gains.sum()/possible_pairs)))
    # Different directions can have different numbers of actual handoffs. One fortunate
    # carry must not receive the same weight as four independent matched carries.
    winner = max(range(len(stats)), key=lambda i: abs(stats[i]["paired_gain"]), default=None)
    if winner is None or abs(stats[winner]["paired_gain"]) <= 1e-8:
        return None, stats
    return (winner, 1 if stats[winner]["paired_gain"] > 0 else -1), stats
