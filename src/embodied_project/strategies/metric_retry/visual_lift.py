"""An opt-in missed-grasp rule using a frozen RGB readout and measured SO-101 joints."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np

from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.metric_contact.gripper_geometry import pad_midpoint_in_gripper
from embodied_project.strategies.tabletop.geometry import kinematics


@dataclass(frozen=True)
class Settings:
    visibility: float = .90
    cross_view_xy_m: float = .030
    min_pad_rise_m: float = .020
    max_cube_rise_m: float = .008
    max_follow_fraction: float = .30
    min_below_pad_m: float = .012
    max_table_center_z_m: float = .035
    max_front_shift_m: float = .020
    interval_ticks: int = 2
    first_vote_tick: int = 6
    consecutive_votes: int = 2


DEFAULT = Settings()
FORMAT = "metric_retry_visual_lift_rule_v1"


def contract(*,legacy=False):
    prior=dict(format=FORMAT,arm="right",color="red",observations="frozen metric front XY and wrist relative XYZ/visibility; measured q",
               settings=asdict(DEFAULT),decision="two consecutive observations during first lift; abort on lost visual evidence")
    if legacy:
        return prior
    return dict(format="metric_retry_visual_lift_rule_v2",visible_cube=prior,separation_settings=asdict(SEPARATION),
                separated_cube="visible stationary front red cube clear of jaws from table-height entry through measured lift; wrist reports absent",
                rule="either route requires its own consecutive agreeing exposures")


def fingerprint(*,legacy=False):
    return sha256(json.dumps(contract(legacy=legacy),sort_keys=True,separators=(",",":")).encode()).hexdigest()


def evidence_for(pinned=None):
    if pinned is None or pinned==fingerprint():
        return SeparatedEvidence()
    if pinned==fingerprint(legacy=True):
        return Evidence()
    raise ValueError("Unknown early-lift rule fingerprint")


def reading_from_metric(q,front_xy,wrist_relative,visibility,arm="right"):
    q,xy,relative=np.asarray(q),np.asarray(front_xy),np.asarray(wrist_relative)
    if (q.shape!=(6,) or xy.shape!=(2,) or relative.shape!=(3,) or not np.isfinite(np.r_[q,relative,visibility]).all()
            or not (np.isfinite(xy).all() or np.isnan(xy).all())):
        raise ValueError("Invalid frozen grasp-vision or joint reading")
    transform=kinematics(arm).gripper(q)
    pad=transform[:3,3]+transform[:3,:3]@pad_midpoint_in_gripper(q[5])
    cube=pad+transform[:3,:3]@relative
    return dict(pad=pad,cube=cube,front=xy,visibility=float(visibility))


class Evidence:
    def __init__(self,settings=DEFAULT):
        self.cfg=settings
        self.reset()

    def reset(self):
        self.entry=None
        self.first_pad=None
        self.votes=0
        self.last_tick=None

    def samples(self,tick,length):
        return tick>=0 and tick<length and (tick%self.cfg.interval_ticks==0 or tick==length-1)

    def update(self,tick,observed):
        cfg=self.cfg
        pad,cube,front=(np.asarray(observed[k],dtype=float) for k in ("pad","cube","front"))
        prob=observed["visibility"]
        if (pad.shape!=(3,) or cube.shape!=(3,) or front.shape!=(2,) or
                not np.isfinite(np.r_[pad,cube,prob]).all() or not 0<=prob<=1
                or not (np.isfinite(front).all() or np.isnan(front).all())):
            raise ValueError("Invalid observed cube or finger positions")
        if self.last_tick is not None and tick<=self.last_tick:
            raise ValueError("Grasp readings must follow the control clock")
        if self.last_tick is None or tick-self.last_tick>cfg.interval_ticks:
            self.votes=0
        self.last_tick=tick
        if tick==0:
            self.first_pad=pad.copy()
        if np.isnan(front).all():
            self.votes=0
            return False, dict(tick=tick,visibility=float(prob),clear_view=False,reason="front_withheld",
                               miss_evidence=False,consecutive_votes=0)
        discrepancy=float(np.linalg.norm(front-cube[:2]))
        clear=prob>=cfg.visibility and discrepancy<=cfg.cross_view_xy_m
        # Establish the pre-lift table reference from a visible cube. If it stays occluded
        # while the jaws depart, abstain for the rest of this attempt.
        if (self.entry is None and self.first_pad is not None and tick<cfg.first_vote_tick and clear
                and np.linalg.norm(pad-self.first_pad)<=.006 and -.008<=cube[2]<=cfg.max_table_center_z_m):
            self.entry=(pad.copy(),cube.copy(),front.copy())
        row=dict(tick=tick,visibility=float(prob),cross_view_xy_m=discrepancy,reference=self.entry is not None,
                 pad_z_m=float(pad[2]),estimated_cube_z_m=float(cube[2]),clear_view=clear)
        evidence=False
        if self.entry is not None and tick>=cfg.first_vote_tick:
            base_pad,base_cube,base_front=self.entry
            rise=float(pad[2]-base_pad[2])
            cube_rise=float(cube[2]-base_cube[2])
            below=float(pad[2]-cube[2])
            front_shift=float(np.linalg.norm(front-base_front))
            evidence=bool(clear and rise>=cfg.min_pad_rise_m and cube_rise<=min(cfg.max_cube_rise_m,cfg.max_follow_fraction*rise)
                          and below>=cfg.min_below_pad_m and -.008<=cube[2]<=cfg.max_table_center_z_m
                          and front_shift<=cfg.max_front_shift_m)
            row.update(pad_rise_m=rise,estimated_cube_rise_m=cube_rise,cube_below_pad_m=below,front_shift_m=front_shift)
        self.votes=self.votes+1 if evidence else 0
        row.update(miss_evidence=evidence,consecutive_votes=self.votes)
        return self.votes>=cfg.consecutive_votes,row

    def observe(self,sensor,obs,tick,right):
        images=obs["images"]
        q=np.asarray(obs["joint_position"])[right]
        xy,relative,visibility=sensor.measure(images["front"],images["right_wrist"],q,"right")["red"]
        return self.update(tick,reading_from_metric(q,xy,relative,visibility))


@dataclass(frozen=True)
class SeparationSettings:
    # Two 30 mm block widths of lateral clearance at table height, verified again after lifting.
    min_xy_separation_m: float = .060
    max_front_motion_m: float = .012
    max_pad_xy_motion_m: float = .020
    min_front_mask_peak: float = .98
    min_front_mask_equivalent_pixels: float = 6.
    max_wrist_visibility: float = .02
    max_entry_pad_z_m: float = .045


SEPARATION = SeparationSettings()


class SeparatedEvidence(Evidence):
    """Also recognize a cube seen stationary well outside the moving jaws by the front camera."""
    def reset(self):
        super().reset()
        self.separated_reference=None
        self.last_separation_tick=None
        self.separation_votes=0

    def update(self,tick,observed):
        positive,row=super().update(tick,observed)
        if row.get("reason")=="front_withheld":
            self.separation_votes=0
            self.last_separation_tick=tick
            return False,row
        cfg=SEPARATION
        pad,front=np.asarray(observed["pad"]),np.asarray(observed["front"])
        separation=float(np.linalg.norm(front-pad[:2]))
        peak=float(observed.get("front_mask_peak",0.))
        pixels=float(observed.get("front_mask_equivalent_pixels",0.))
        front_clear=peak>=cfg.min_front_mask_peak and pixels>=cfg.min_front_mask_equivalent_pixels
        confirming=(front_clear and observed["visibility"]<=cfg.max_wrist_visibility
                    and separation>=cfg.min_xy_separation_m)
        if (self.separated_reference is None and self.first_pad is not None and tick<self.cfg.first_vote_tick
                and confirming and -.008<=pad[2]<=cfg.max_entry_pad_z_m and np.linalg.norm(pad-self.first_pad)<=.006):
            self.separated_reference=(pad.copy(),front.copy())
        separated=False
        if self.separated_reference is not None and tick>=self.cfg.first_vote_tick:
            base_pad,base_front=self.separated_reference
            pad_rise=float(pad[2]-base_pad[2])
            front_motion=float(np.linalg.norm(front-base_front))
            pad_motion=float(np.linalg.norm(pad[:2]-base_pad[:2]))
            separated=bool(confirming and pad_rise>=self.cfg.min_pad_rise_m
                           and front_motion<=cfg.max_front_motion_m and pad_motion<=cfg.max_pad_xy_motion_m)
            row.update(separated_pad_rise_m=pad_rise,separated_front_shift_m=front_motion,
                       separated_pad_xy_shift_m=pad_motion)
        if self.last_separation_tick is None or tick-self.last_separation_tick>self.cfg.interval_ticks:
            self.separation_votes=0
        self.last_separation_tick=tick
        self.separation_votes=self.separation_votes+1 if separated else 0
        enough=self.separation_votes>=self.cfg.consecutive_votes
        row.update(front_mask_peak=peak,front_mask_equivalent_pixels=pixels,front_pad_xy_m=separation,
                   separated_reference=self.separated_reference is not None,separation_votes=self.separation_votes,
                   separated_miss_evidence=separated,reason="visible_cube_stayed_low" if positive else
                   "stationary_cube_outside_jaws" if enough else None)
        return positive or enough,row

    def observe(self,sensor,obs,tick,right):
        images=obs["images"]
        q=np.asarray(obs["joint_position"])[right]
        fronts=np.asarray(images["front"])[None]
        front=sensor.encode_views(fronts)
        wrist=sensor.encode_views(np.asarray(images["right_wrist"])[None])
        xy=sensor.front_xy_batch(fronts,("red",),encoded=front)["red"][0]
        relative,visible=sensor.wrist_encoded(wrist,q[None],"right")["red"]
        reading=reading_from_metric(q,xy,relative[0].cpu().numpy(),float(visible[0]))
        # These are frozen learned mask moments at the native network resolution (96x128).
        moments=front.red[0] if sensor.legacy_lift else front.moments[0,sensor.colors.index("red")]
        reading.update(front_mask_peak=float(moments[-1]),front_mask_equivalent_pixels=float(moments[-2])**2*np.prod(IMAGE_HW))
        return self.update(tick,reading)
