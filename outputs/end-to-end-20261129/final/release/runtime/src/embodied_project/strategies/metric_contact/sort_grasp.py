"""A Sort lift-to-transit check from the active wrist, front RGB and measured joints."""

import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.perception.camera_model import front_camera_matrix, front_pixels_on_plane
from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.tabletop.geometry import kinematics
from .gripper_geometry import PAD_POINTS, pad_midpoint_in_gripper


COLORS={"right":"red","left":"green"}
VERDICTS=("carried","miss","uncertain")
FORMAT="sort_rgb_grasp_check_v1"


def read(sensor,obs,arm):
    if arm not in COLORS or not (sensor.task == "sort" or (sensor.task == "stack" and arm == "right")):
        raise ValueError("Pickup verification requires the matching task and wrist")
    color=COLORS[arm]
    q=np.asarray(obs["joint_position"])[ARM_INDEX[arm]]
    images=obs["images"]
    fronts=np.asarray(images["front"])[None]
    front=sensor.encode_views(fronts)
    wrist=sensor.encode_views(np.asarray(images[arm+"_wrist"])[None])
    front_xy=sensor.front_xy_batch(fronts,(color,),encoded=front)[color][0]
    relative,prob=sensor.wrist_encoded(wrist,q[None],arm)[color]
    relative=relative[0].cpu().numpy()
    moment=front.moments[0,sensor.colors.index(color)].float().cpu().numpy()
    rotation=kinematics(arm).gripper(q)
    local_pad=pad_midpoint_in_gripper(q[5])
    pad=rotation[:3,3]+rotation[:3,:3]@local_pad
    # Convert the learned silhouette centroid to a table-plane ray intersection. Its
    # change within this episode is evidence, independent of the wrist's depth regressor.
    h,w=IMAGE_HW
    pixel=np.clip(np.rint((moment[:2]+1)*.5*np.array([w-1,h-1])),[0,0],[w-1,h-1]).astype(int)
    silhouette=front_pixels_on_plane(pixel[None],CUBE_HALF_SIZE_M,width=w,height=h)[0,:2]
    width=2*np.linalg.norm(local_pad-np.asarray(PAD_POINTS["gripper_link"][:3]))
    return dict(pad=pad,cube=pad+rotation[:3,:3]@relative,relative=relative,front_xy=front_xy,
                table_ray_xy=silhouette,front_peak=float(moment[6]),front_area=float(moment[5])**2*w*h,
                visible=float(prob[0]),jaw_width_m=float(width),jaw_angle_rad=float(q[5]))


class SortGraspCheck:
    """Use one instance per pickup. Continue the lift or hold with increasing ticks until resolved."""
    def __init__(self,arm, *, pick_xy=None):
        if arm not in COLORS:
            raise ValueError("Unknown Sort arm")
        self.arm=arm
        self.color=COLORS[arm]
        self.pick_xy = None if pick_xy is None else np.asarray(pick_xy, dtype=float).copy()
        self.pick_seen_at_close = False
        self.required_cameras=("front",arm+"_wrist")
        self.state="uncertain"
        self.entry_pad=self.entry_cube=self.entry_relative=self.entry_ray=self.entry_front=None
        self.carried_votes=self.miss_votes=0
        self.history=[]
        self.first_carried=self.first_miss=None

    @staticmethod
    def wants_frame(tick,length):
        return tick>=0 and (tick%2==0 or tick>=length-1)

    @property
    def blocks_transit(self):
        return self.state!="carried"

    def needs_hold(self,tick,length):
        return tick>=length-1 and self.state=="uncertain"

    @property
    def diagnostics(self):
        return dict(format=FORMAT if self.pick_xy is None else "anchored_rgb_grasp_check_v2",
                    arm=self.arm,color=self.color,state=self.state,samples=len(self.history),
                    first_carried_tick=self.first_carried,first_miss_tick=self.first_miss,
                    last=self.history[-1] if self.history else None)

    def observe(self,sensor,obs,tick,length):
        if not self.wants_frame(tick,length) or (self.history and tick==self.history[-1]["tick"]):
            return self.state
        return self.update(read(sensor,obs,self.arm),tick,length)

    def update(self,row,tick,length):
        if tick<0 or length<1 or (self.history and tick<=self.history[-1]["tick"]):
            raise ValueError("Expected increasing control ticks for a single Sort pickup")
        pad,cube,rel,front,ray=(np.asarray(row[k],float) for k in ("pad","cube","relative","front_xy","table_ray_xy"))
        if any(x.shape!=shape for x,shape in ((pad,(3,)),(cube,(3,)),(rel,(3,)),(front,(2,)),(ray,(2,)))):
            raise ValueError("Invalid Sort RGB/encoder reading")
        front_available=np.isfinite(front).all()
        finite=(front_available or np.isnan(front).all()) and np.isfinite(
            np.r_[pad,cube,rel,ray,row["visible"],row["front_peak"],row["front_area"],row["jaw_width_m"]]).all()
        if not finite:
            self.carried_votes=self.miss_votes=0
            self.state="uncertain"
            self.history.append(dict(tick=int(tick),state=self.state,reason="nonfinite_reading"))
            return self.state
        front_clear=bool(row["front_peak"]>=.90 and row["front_area"]>=5.)
        wrist_clear=bool(row["visible"]>=.75)
        if self.history and tick-self.history[-1]["tick"]>2:
            self.carried_votes=self.miss_votes=0
        if tick<=4:
            if self.entry_pad is None:
                self.entry_pad=pad.copy()
            if self.entry_pad is not None and np.linalg.norm(pad-self.entry_pad)<=.008:
                if self.entry_cube is None and wrist_clear:
                    self.entry_cube,self.entry_relative=cube.copy(),rel.copy()
                if (self.pick_xy is not None and row["visible"] >= .95 and np.linalg.norm(rel) <= .023
                        and abs(cube[2] - CUBE_HALF_SIZE_M) <= CUBE_HALF_SIZE_M
                        and np.linalg.norm(cube[:2] - self.pick_xy) <= .025):
                    self.pick_seen_at_close = True
                if self.entry_ray is None and front_clear:
                    self.entry_ray=ray.copy()
                if self.entry_front is None and front_clear and front_available:
                    self.entry_front=front.copy()
        dpad=pad-self.entry_pad if self.entry_pad is not None else np.zeros(3)
        rise=float(dpad[2])
        dz=float(cube[2]-self.entry_cube[2]) if self.entry_cube is not None else None
        front_error=float(np.linalg.norm(front-cube[:2])) if wrist_clear and front_available else None
        attached=float(np.linalg.norm(rel-self.entry_relative)) if self.entry_relative is not None and wrist_clear else None
        ray_motion=held_error=None
        if self.entry_ray is not None and front_clear:
            ray_motion=float(np.linalg.norm(ray-self.entry_ray))
            # Predicted change of a table-plane projection when an attached block rises with the pads.
            eye=front_camera_matrix()[:3,3]
            scale=(eye[2]-CUBE_HALF_SIZE_M)/max(.12,eye[2]-CUBE_HALF_SIZE_M-rise)
            moving_ray=eye[:2]+(self.entry_ray+dpad[:2]-eye[:2])*scale
            held_error=float(np.linalg.norm(ray-moving_ray))
        front_agrees=front_clear and front_error is not None and front_error<=.035
        loaded=bool(.027<=row["jaw_width_m"]<=.052)
        near=bool(wrist_clear and np.linalg.norm(rel)<=.030 and abs(pad[2]-cube[2])<=.023)
        lifted=bool(near and rise>=.020 and cube[2]>=.036 and
                    (dz>=max(.014,.56*rise) if dz is not None else cube[2]>=.052))
        steady=attached is not None and attached<=.019
        ray_follows=held_error is not None and held_error<=.024
        # The overhead projection can have little parallax near the camera axis. A clearly
        # visible elevated target following the wrist plus loaded aperture is also positive evidence.
        carried=bool(lifted and (steady or (loaded and rise>=.036))
                     and (front_agrees or (front_clear and ray_follows and loaded)))
        # A cube inside correctly closed pads is often hidden in the overhead silhouette.
        # A withheld XY can use the pre-grasp front fix only if the wrist saw that cube
        # between the pads at table height. A conflicting current front fix still vetoes it.
        close_front=front_error is not None and front_error<=.025
        anchored_pick = self.pick_seen_at_close and not front_available
        occluded_carried=bool(not front_clear and (close_front or anchored_pick) and lifted and row["visible"]>=.95
                              and rise>=.035 and cube[2]>=.052 and dz is not None and .70*rise<=dz<=1.35*rise
                              and attached is not None and attached<=.013 and np.linalg.norm(rel)<=.023
                              and .029<=row["jaw_width_m"]<=.048)
        low=bool(wrist_clear and rise>=.020 and cube[2]<=.033 and pad[2]-cube[2]>=.019
                 and (dz is None or dz<=max(.008,.35*rise)))
        on_table=ray_motion is not None and ray_motion<=.018
        missed=bool(low and front_agrees and (on_table or np.linalg.norm(rel)>=.042
                                              or (not loaded and rise>=.030)))
        # An obscured front silhouette cannot by itself justify opening. Here the wrist
        # positively sees the matching cube remaining near the table and below an empty jaw.
        occluded_miss=bool(not front_clear and close_front and low and row["visible"]>=.95
                           and rise>=.033 and cube[2]<=.028 and pad[2]-cube[2]>=.032
                           and np.linalg.norm(rel)>=.040 and row["jaw_width_m"]<=.030)
        if self.entry_front is not None and front_available and front_clear and row["visible"]<=.02 and rise>=.025:
            # The active color is positively located clear of the jaws in two consecutive front exposures.
            separated=np.linalg.norm(front-pad[:2])>=.060 and np.linalg.norm(self.entry_front-self.entry_pad[:2])>=.060
            missed=missed or bool(separated and on_table and np.linalg.norm(front-self.entry_front)<=.018)
        self.carried_votes=self.carried_votes+1 if carried or occluded_carried else 0
        self.miss_votes=self.miss_votes+1 if missed or occluded_miss else 0
        self.state="uncertain"
        if self.carried_votes>=(3 if occluded_carried else 2):
            self.state="carried"
        elif self.miss_votes>=(3 if occluded_miss else 2):
            self.state="miss"
        if self.state=="carried" and self.first_carried is None:
            self.first_carried=tick
        if self.state=="miss" and self.first_miss is None:
            self.first_miss=tick
        self.history.append(dict(tick=int(tick),state=self.state,front_clear=front_clear,wrist_visible_probability=float(row["visible"]),
                                 front_mask_peak=float(row["front_peak"]),front_mask_equivalent_pixels=float(row["front_area"]),
                                 pad_rise_m=rise,cube_z_m=float(cube[2]),cube_rise_m=dz,attachment_change_m=attached,
                                 front_wrist_xy_error_m=front_error,front_table_motion_m=ray_motion,
                                 front_carried_ray_error_m=held_error,jaw_width_m=float(row["jaw_width_m"]),
                                 anchored_pick=bool(occluded_carried and anchored_pick),
                                 carried_votes=self.carried_votes,miss_votes=self.miss_votes))
        return self.state
