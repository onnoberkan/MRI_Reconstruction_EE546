"""fastMRI-style normalized U-Net, adapted to the pilot's [B,2,H,W] interface.

Architecture reference (inspected 2026-12-15):
https://github.com/facebookresearch/fastMRI/blob/main/fastmri/models/unet.py
https://github.com/facebookresearch/fastMRI/blob/main/fastmri/models/varnet.py

This implements that architectural recipe locally, without a fastmri dependency.
It is not a verified snapshot of the 2020 paper's training implementation.
Differences: stabilized input std, configurable pooling-depth padding, and the
pilot's small-output initialization and bounded, fixed-map outer cascades.
"""
import torch
from torch import nn
from torch.nn import functional as F


class FeatureBlock(nn.Sequential):
    def __init__(self, cin, cout):
        layers = []
        for incoming in (cin, cout):
            layers.extend([
                nn.Conv2d(incoming, cout, 3, padding=1, bias=False),
                nn.InstanceNorm2d(cout, affine=False, track_running_stats=False),
                nn.LeakyReLU(0.2, inplace=False),
            ])
        super().__init__(*layers)


class FastMRIRefiner(nn.Module):
    """Four average-pool scales, normalized features, learned 2x upsampling.

    Real and imaginary input channels are normalized independently per example.
    Output normalization is reversed, as in fastMRI's NormUnet. No dropout.
    """
    def __init__(self, width=8, pools=4):
        super().__init__()
        if width < 1 or pools < 1:
            raise ValueError("Width and pool count must be positive")
        self.pools = pools
        widths = [width * 2**level for level in range(pools)]
        self.enc = nn.ModuleList()
        incoming = 2
        for outgoing in widths:
            self.enc.append(FeatureBlock(incoming, outgoing))
            incoming = outgoing
        self.bottom = FeatureBlock(incoming, incoming * 2)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        incoming *= 2
        for outgoing in reversed(widths):
            self.up.append(nn.Sequential(
                nn.ConvTranspose2d(incoming, outgoing, 2, stride=2, bias=False),
                nn.InstanceNorm2d(outgoing, affine=False, track_running_stats=False),
                nn.LeakyReLU(0.2, inplace=False),
            ))
            self.dec.append(FeatureBlock(outgoing * 2, outgoing))
            incoming = outgoing
        self.out = nn.Conv2d(width, 2, 1)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 2:
            raise ValueError("Expected real/imaginary channels [B,2,H,W]")
        h, w = image.shape[-2:]
        multiple = 2**self.pools
        # InstanceNorm needs more than one spatial element at the bottleneck.
        if min(h, w) < multiple or max(h, w) <= multiple:
            raise ValueError("Input is too small for the normalized U-Net bottleneck")
        mean = image.mean(dim=(-2, -1), keepdim=True)
        std = image.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        x = (image - mean) / std
        ph, pw = (-h) % multiple, (-w) % multiple
        top, left = ph // 2, pw // 2
        x = F.pad(x, (left, pw - left, top, ph - top))
        skips = []
        for block in self.enc:
            x = block(x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.bottom(x)
        for up, block, skip in zip(self.up, self.dec, reversed(skips)):
            x = block(torch.cat((up(x), skip), dim=1))
        x = self.out(x)[..., top:top + h, left:left + w]
        return x * std + mean
