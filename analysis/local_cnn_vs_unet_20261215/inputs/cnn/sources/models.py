"""Image refiners inside identical fixed-sensitivity k-space cascades.

The original three refiners have no spatial normalization or dropout. The
optional fastmri_unet refiner adds normalization and learned upsampling.
"""
import torch
from torch import nn
from torch.nn import functional as F

from physics import expand, reduce, rss
from fastmri_refiner import FastMRIRefiner


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ConvRefiner(nn.Module):
    def __init__(self, width, dilated=False):
        super().__init__()
        # RF side length: 21 (ordinary), 353 (dilated), away from boundaries.
        dilations = [1, 2, 4, 8, 16, 32, 64, 32, 16, 1] if dilated else [1] * 10
        channels = [2] + [width] * (len(dilations) - 1) + [2]
        layers = []
        for i, dilation in enumerate(dilations):
            layers.append(nn.Conv2d(channels[i], channels[i + 1], 3,
                                    padding=dilation, dilation=dilation))
            if i != len(dilations) - 1:
                layers.append(nn.LeakyReLU(0.1, inplace=False))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(0.1),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(0.1))


class SmallUNet(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.enc = nn.ModuleList([conv_block(2, width), conv_block(width, 2 * width),
                                  conv_block(2 * width, 4 * width), conv_block(4 * width, 8 * width)])
        self.bottom = conv_block(8 * width, 16 * width)
        self.dec = nn.ModuleList([conv_block(24 * width, 8 * width),
                                  conv_block(12 * width, 4 * width),
                                  conv_block(6 * width, 2 * width), conv_block(3 * width, width)])
        self.out = nn.Conv2d(width, 2, 1)

    def forward(self, x):
        skips = []
        for block in self.enc:
            x = block(x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.bottom(x)
        for block, skip in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = block(torch.cat([x, skip], dim=1))
        return self.out(x)


def matching_cnn_width(unet_width):
    target = count_parameters(SmallUNet(unet_width))
    # Closed-form count for a ten-layer CNN, including biases.
    return min(range(4, 513), key=lambda w: abs((72 * w * w + 45 * w + 2) - target))


class Cascade(nn.Module):
    def __init__(self, refiner):
        super().__init__()
        self.refiner = refiner
        # Bounded to (0,2); the complete learned cascade need not be contractive.
        self.dc_logit = nn.Parameter(torch.zeros(()))

    def forward(self, k, y, mask, sens):
        image = reduce(k, sens)
        channels = torch.view_as_real(image).permute(0, 3, 1, 2).contiguous()
        correction = self.refiner(channels)
        correction = torch.view_as_complex(correction.permute(0, 2, 3, 1).contiguous())
        eta = 2 * self.dc_logit.sigmoid()
        # Implementation convention: subtract predicted correction.
        return k - eta * mask * (k - y) - expand(correction, sens)


class PilotVarNet(nn.Module):
    def __init__(self, kind, cascades=2, unet_width=8, cnn_width=None):
        super().__init__()
        if kind not in {"local", "dilated", "unet", "fastmri_unet"} or cascades < 1 or unet_width < 1:
            raise ValueError("Invalid refiner or cascade count")
        if cnn_width is not None and (kind not in {"local", "dilated"}
                                      or not isinstance(cnn_width, int) or cnn_width < 1):
            raise ValueError("cnn_width must be a positive integer for a local/dilated CNN")
        # Preserve legacy auto-matching when loading existing pilot checkpoints.
        width = matching_cnn_width(unet_width) if cnn_width is None else cnn_width
        self.config = dict(kind=kind, cascades=cascades, unet_width=unet_width)
        if cnn_width is not None:
            self.config["cnn_width"] = cnn_width
        self.cnn_width = width
        self.cascades = nn.ModuleList([
            Cascade(FastMRIRefiner(unet_width) if kind == "fastmri_unet" else
                    SmallUNet(unet_width) if kind == "unet" else
                    ConvRefiner(width, dilated=kind == "dilated"))
            for _ in range(cascades)
        ])
        # Small final-layer weights, preserving the original pilot initialization.
        # The normalized refiner also restores its input-channel means, so its
        # complete initial correction need not be near zero.
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, a=0.2 if kind == "fastmri_unet" else 0.1)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for cascade in self.cascades:
            last = cascade.refiner.out if kind in {"unet", "fastmri_unet"} else cascade.refiner.layers[-1]
            with torch.no_grad():
                last.weight.mul_(0.01)

    def forward(self, y, mask, sens):
        k = y
        for cascade in self.cascades:
            k = cascade(k, y, mask, sens)
        return rss(k)


if __name__ == "__main__":
    for kind in ["local", "dilated", "unet"]:
        model = PilotVarNet(kind)
        print(kind, count_parameters(model), "CNN width", model.cnn_width)
