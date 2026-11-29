"""Pixel-space residual alignment of the two colored cubes in a frozen Stack scene."""

from math import log, pi
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from embodied_project.strategies.control.contract import IMAGE_HW, rgb_batch


FORMAT = "stack_precision_alignment_rgb_residual_v1"
SCHEMA = dict(image_hw=list(IMAGE_HW), grid_hw=[48,64], colors=["red","green"], views=["front","right_wrist"],
              inputs=["uint8 RGB pixels","right-arm encoders","original XYZ metres","original readiness probability"],
              xyz_residual_bound_m=[.02,.02,.015], log_odds_clip=1e-6,
              architecture="per-view learned color attention, local features, centroids, signed red-green displacement, covariance, 4x4 mass; residual fusion v1")


class RGBInputs(NamedTuple):
    front: torch.Tensor
    wrist: torch.Tensor
    q: torch.Tensor
    original_xyz: torch.Tensor
    original_probability: torch.Tensor


class ColorLocations(nn.Module):
    channels=16
    features_per_color=channels+2+3+1+1+16

    def __init__(self):
        super().__init__()
        self.texture=nn.Sequential(nn.Conv2d(3,self.channels,5,stride=2,padding=2),nn.GroupNorm(4,self.channels),nn.SiLU(),
            nn.Conv2d(self.channels,self.channels,3,padding=1),nn.GroupNorm(4,self.channels),nn.SiLU(),
            nn.Conv2d(self.channels,self.channels,3,padding=2,dilation=2),nn.GroupNorm(4,self.channels),nn.SiLU())
        self.attention=nn.Conv2d(self.channels,2,1)
        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)
        height,width=SCHEMA["grid_hw"]
        y,x=torch.meshgrid((torch.arange(height)+.5)*2/height-1,(torch.arange(width)+.5)*2/width-1,indexing="ij")
        self.register_buffer("coordinates",torch.stack((x,y)).flatten(1).T.contiguous(),persistent=False)

    def forward(self,pixels):
        if pixels.ndim!=4 or pixels.shape[1:]!=(3,*IMAGE_HW) or pixels.dtype!=torch.uint8:
            raise ValueError("Expected native Stack RGB [B,3,96,128] uint8")
        rgb=pixels.float()/255
        texture=self.texture(rgb)
        red,green,blue=F.avg_pool2d(rgb,2).unbind(1)
        brightness=torch.maximum(torch.maximum(red,green),blue).clamp_min(.15)
        chroma=torch.stack(((red-torch.maximum(green,blue))/brightness,(green-torch.maximum(red,blue))/brightness),dim=1)
        logits=self.attention(texture)+12*chroma
        weights=logits.flatten(2).softmax(dim=-1)
        centroid=weights@self.coordinates
        d=self.coordinates[None,None,:,:]-centroid[:,:,None,:]
        cov=(weights[:,:,:,None]*torch.stack((d[...,0].square(),d[...,0]*d[...,1],d[...,1].square()),dim=-1)).sum(2)
        descriptors=weights@texture.flatten(2).transpose(1,2)
        color_strength=(weights*chroma.flatten(2)).sum(-1,keepdim=True)
        entropy=-(weights*weights.clamp_min(1e-12).log()).sum(-1,keepdim=True)/log(weights.shape[-1])
        # Retain mass in distinct regions when a color mask has several possible components.
        regions=F.adaptive_avg_pool2d(weights.reshape_as(chroma),(4,4)).flatten(2)*(weights.shape[-1]/16)
        colors=torch.cat((descriptors,centroid,cov,color_strength,entropy,regions),dim=-1).flatten(1)
        return torch.cat((colors,centroid[:,0]-centroid[:,1]),dim=1)


class RGBResidualHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.front=ColorLocations()
        self.wrist=ColorLocations()
        size=4*ColorLocations.features_per_color+4+6+3+1
        self.fusion=nn.Sequential(nn.Linear(size,128),nn.LayerNorm(128),nn.SiLU(),
                                  nn.Linear(128,64),nn.LayerNorm(64),nn.SiLU())
        self.output=nn.Linear(64,4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.register_buffer("scale",torch.tensor(SCHEMA["xyz_residual_bound_m"]))

    def forward(self,obs):
        original_logit=torch.logit(obs.original_probability.float().reshape(-1),eps=SCHEMA["log_odds_clip"])
        z=torch.cat((self.front(obs.front),self.wrist(obs.wrist),obs.q/pi,
                     (obs.original_xyz/.02).clamp(-6,6),original_logit[:,None]/8),dim=1)
        residual=self.output(self.fusion(z))
        return obs.original_xyz+self.scale*residual[:,:3].tanh(),original_logit+residual[:,3]

    def exposure(self,front,wrist,q,original_xyz,original_logit):
        device=original_xyz.device
        pixels=[torch.from_numpy(rgb_batch(np.asarray(rgb)[None])).to(device) for rgb in (front,wrist)]
        obs=RGBInputs(*pixels,torch.as_tensor(np.asarray(q,np.float32)[None],device=device),original_xyz,original_logit.sigmoid())
        return self(obs)


def restore(record,device):
    if record.get("rgb_schema")!=SCHEMA or "rgb_network" not in record or not record.get("source_alignment_sha256"):
        raise ValueError("Incompatible raw-RGB residual alignment checkpoint")
    head=RGBResidualHead()
    head.load_state_dict(record["rgb_network"])
    return head.requires_grad_(False).to(device).eval()
