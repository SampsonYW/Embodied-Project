"""A supervised missed-grasp readout over frozen RGB features and measured right-arm joints."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import TASKS


FORMAT = "metric_retry_monitor_v1"
EARLY_TICK = 12
LIFT_PHASE_TICKS = 26
CAMERAS = ("front","right_wrist")
FRAME_SIZE = 50
INPUT_SIZE = 2*FRAME_SIZE+1
SCHEMA = dict(front="metric red XY, red mask moments and 3x4 red probability grid",
    wrist="metric red/pad relative XYZ, visibility, red mask moments and 3x4 red probability grid",
    proprio="six measured right-arm joints in radians / pi", input="current frame, current minus phase-entry frame, phase fraction",
    phase=3,early_tick=EARLY_TICK,final_tick=LIFT_PHASE_TICKS-1,positive_label="clear missed grasp")


def visual_shape(encoded,sensor):
    if sensor.legacy_lift:
        stats,mask = encoded.red,encoded.context[:,-1:]
    else:
        c = list(sensor.colors).index("red")
        stats,mask = encoded.moments[:,c],encoded.masks[:,c:c+1]
    coarse = F.adaptive_avg_pool2d(mask.float(),(3,4)).flatten(1)
    return torch.cat([stats.float(),coarse],dim=-1)


@torch.inference_mode()
def encode(sensor,front_hwc,wrist_hwc,q):
    """This function is shared verbatim by dataset extraction and deployed inference."""
    if len(front_hwc)!=len(wrist_hwc) or np.asarray(q).shape!=(len(front_hwc),6):
        raise ValueError("Expected matching front RGB, right wrist RGB and joint measurements")
    front,wrist = sensor.encode_views(front_hwc),sensor.encode_views(wrist_hwc)
    xy = sensor.front_encoded(front,("red",))["red"]
    relative,visible = sensor.wrist_encoded(wrist,q,"right")["red"]
    measured = torch.as_tensor(q,dtype=torch.float32,device=xy.device)
    features = torch.cat([xy/.25,relative/.10,visible[:,None],measured/torch.pi,
                          visual_shape(front,sensor),visual_shape(wrist,sensor)],dim=-1)
    if features.shape!=(len(front_hwc),FRAME_SIZE) or not torch.isfinite(features).all():
        raise ValueError("Invalid learned visual features for missed-grasp monitoring")
    return features.float().cpu().numpy()


def example(start,current,tick):
    start,current = np.asarray(start,np.float32),np.asarray(current,np.float32)
    if start.shape!=current.shape or start.shape[-1]!=FRAME_SIZE or tick not in (EARLY_TICK,LIFT_PHASE_TICKS-1):
        raise ValueError("Unexpected missed-grasp decision phase or feature shape")
    clock = np.full((*start.shape[:-1],1),tick/(LIFT_PHASE_TICKS-1),np.float32)
    return np.concatenate([current,current-start,clock],axis=-1)


class Monitor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(INPUT_SIZE))
        self.register_buffer("scale",torch.ones(INPUT_SIZE))
        self.head = nn.Sequential(nn.Linear(INPUT_SIZE,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,x):
        return self.head(((x-self.center)/self.scale).clamp(-8.,8.)).squeeze(-1)

    @torch.inference_mode()
    def probability(self,start,current,tick):
        x = torch.from_numpy(example(start,current,tick)).to(self.center.device)
        return float(self(x).sigmoid().item())


def load(path,task=None,device="cpu",vision_sha256=None):
    record = torch.load(Path(path),map_location="cpu",weights_only=True)
    if (record.get("format")!=FORMAT or record.get("schema")!=SCHEMA or record.get("task") not in TASKS
            or (task is not None and record["task"]!=task) or not record.get("vision_sha256")
            or (vision_sha256 is not None and record["vision_sha256"]!=vision_sha256)
            or not 0<=record.get("threshold",-1)<=1.000001):
        raise ValueError("Incompatible grasp monitor or visual bundle")
    net = Monitor()
    net.load_state_dict(record.pop("network"))
    if any(not torch.isfinite(x).all() for x in net.state_dict().values()) or torch.any(net.scale<=0):
        raise ValueError("Invalid grasp monitor parameters")
    return net.to(device).eval(),record
