import numpy as np
import pytest
import torch

from embodied_project.strategies.metric_contact import stack_alignment_rgb as rgb


def images():
    batch=torch.zeros(2,3,96,128,dtype=torch.uint8)
    batch[:,1,40:48,65:73]=255
    batch[0,0,40:48,52:60]=255
    batch[1,0,40:48,54:62]=255
    return batch


@torch.inference_mode()
def test_red_green_displacement_resolves_a_two_pixel_shift():
    torch.set_num_threads(1)
    encoder=rgb.ColorLocations().eval()
    features=encoder(images())
    # Both red positions lie in the same 16-pixel-wide cell of the original 6x8 grid.
    change=features[1,-2:]-features[0,-2:]
    assert .025<float(change[0])<.035 and abs(float(change[1]))<1e-5


@torch.inference_mode()
def test_zero_residual_and_deployed_exposure_replay():
    torch.set_num_threads(1)
    model=rgb.RGBResidualHead().eval()
    pixels=images()
    q=torch.tensor([[.3,-.5,0.,.1,.5,.2],[.3,-.5,0.,.1,.5,.2]])
    geometry=torch.tensor([[.005,-.007,.002],[.006,.002,-.001]])
    logit=torch.tensor([-1.,2.])
    args=rgb.RGBInputs(pixels,pixels,q,geometry,logit.sigmoid())
    xy,p=model(args)
    torch.testing.assert_close(xy,geometry)
    torch.testing.assert_close(p,logit)
    model.output.bias.copy_(torch.tensor([.1,-.2,.3,.5]))
    predicted,ready=model(args)
    restored=rgb.restore(dict(rgb_schema=rgb.SCHEMA,rgb_network=model.state_dict(),source_alignment_sha256="a"*64),"cpu")
    frame=pixels[0].permute(1,2,0).numpy()
    direct,trusted=restored.exposure(frame,frame,q[0].numpy(),geometry[:1],logit[:1])
    torch.testing.assert_close(direct,predicted[:1])
    torch.testing.assert_close(trusted,ready[:1])
    assert np.max(np.abs((predicted-geometry).numpy()))<.02
    assert not any(p.requires_grad for p in restored.parameters())


def test_rejects_altered_raw_rgb_schema():
    with pytest.raises(ValueError,match="Incompatible"):
        rgb.restore(dict(rgb_schema={"image_hw":[48,64]},rgb_network={},source_alignment_sha256="b"*64),"cpu")
