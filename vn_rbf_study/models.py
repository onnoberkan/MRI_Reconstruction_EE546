"""Matched RBF/U-Net refiners with an explicit shared image or k-space state."""
import torch
from torch import nn
from legacy_models import PilotVarNet as LegacyVarNet, Cascade, count_parameters
from physics import expand, reduce, rss
from rbf_refiner import RBFRefiner


class ImageCascade(Cascade):
    def forward(self, image, y, mask, sens):
        channels = torch.view_as_real(image).permute(0, 3, 1, 2).contiguous()
        correction = self.refiner(channels)
        correction = torch.view_as_complex(correction.permute(0, 2, 3, 1).contiguous())
        gradient = reduce(mask * (expand(image, sens) - y), sens)
        return image - 2 * self.dc_logit.sigmoid() * gradient - correction


class PilotVarNet(nn.Module):
    def __init__(self, kind, cascades=2, unet_width=8, cnn_width=None,
                 state_domain='image', rbf_filters=48, rbf_limit=1.0, filter_chunk=16):
        super().__init__()
        if kind not in {'rbf', 'fastmri_unet'} or state_domain not in {'image', 'kspace'} or cascades < 1:
            raise ValueError('Invalid refiner, state domain or cascade count')
        if cnn_width is not None:
            raise ValueError('This study varies RBF filters or U-Net width, not CNN width')
        self.config = dict(kind=kind, cascades=cascades, unet_width=unet_width, state_domain=state_domain)
        self.cnn_width = None
        if kind == 'fastmri_unet':
            # The exact existing initialization, modules and parameter names.
            base = LegacyVarNet(kind, cascades, unet_width)
            self.cascades = base.cascades
            if state_domain == 'image':
                self.cascades = nn.ModuleList([ImageCascade(c.refiner) for c in base.cascades])
        else:
            self.config.update(rbf_filters=rbf_filters, rbf_limit=rbf_limit, filter_chunk=filter_chunk)
            stage = ImageCascade if state_domain == 'image' else Cascade
            self.cascades = nn.ModuleList([stage(RBFRefiner(rbf_filters, rbf_limit, filter_chunk))
                                          for _ in range(cascades)])

    def project_parameters_(self):
        for stage in self.cascades:
            if isinstance(stage.refiner, RBFRefiner):
                stage.refiner.project_parameters_()

    def forward(self, y, mask, sens):
        if self.config['state_domain'] == 'kspace':
            state = y
            for stage in self.cascades:
                state = stage(state, y, mask, sens)
            return rss(state)
        state = reduce(y, sens)
        for stage in self.cascades:
            state = stage(state, y, mask, sens)
        # RSS of the sensitivity-expanded image, preserving map normalization
        # factors even if numerical stabilizers make sum|S_i|^2 differ from one.
        return (state[:, None] * sens).abs().square().sum(dim=1).clamp_min(1e-16).sqrt()
