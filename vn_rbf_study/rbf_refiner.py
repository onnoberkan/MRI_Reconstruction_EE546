"""VN-style filter -> Gaussian-RBF activation -> tied adjoint filter.

Paper: https://arxiv.org/abs/1704.00447
Released normalization-adapted settings: VLOGroup/mri-variationalnetwork,
configs/mri_vn.yaml (31 nodes, [-1,1], linear activation init scale .04).
Zero padding gives an exact finite-grid analysis/adjoint pair. The released
TensorFlow boundary extension/crop and optimizer are not reproduced here.
"""
import math
import os
import importlib.util
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


def gaussian_activation(response, coefficients, centers, sigma):
    basis = torch.exp(-0.5 * ((response.unsqueeze(-1) - centers) / sigma).square())
    return (basis * coefficients[None, :, None, None, :]).sum(dim=-1)


@lru_cache(maxsize=4)
def _activation_function(device_type, device_index, enabled):
    if (enabled and device_type == 'cuda' and torch.cuda.get_device_capability(device_index)[0] >= 8
            and importlib.util.find_spec('triton') is not None):
        # Inductor fuses the broadcast/Gaussian/reduction expressions. No AMP,
        # TF32, node truncation or approximation of the RBF basis is requested.
        return torch.compile(gaussian_activation, fullgraph=True, dynamic=False)
    return gaussian_activation


def activation_backend(device):
    enabled = os.environ.get('VN_COMPILE_RBF', '1') == '1'
    function = _activation_function(device.type, device.index, enabled)
    return 'torch.compile-fp32' if function is not gaussian_activation else 'eager-fp32'


def filter_chunk(x, kernels, coefficients, centers, sigma):
    response = F.conv2d(x, kernels, padding=5)
    function = _activation_function(x.device.type, x.device.index,
                                    os.environ.get('VN_COMPILE_RBF', '1') == '1')
    activation = function(response, coefficients, centers, sigma)
    return F.conv_transpose2d(activation, kernels, padding=5)


class _StreamingRegularizer(torch.autograd.Function):
    """Recompute one filter chunk at a time in backward; first-order AD only.

    Saving every chunk's responses would still scale activation memory with
    the whole filter bank. This function saves only x/parameters, and sums the
    exact gradients of each chunk, including both uses of the tied kernels.
    """
    @staticmethod
    def forward(ctx, x, kernels, coefficients, centers, sigma, chunk_size):
        ctx.save_for_backward(x, kernels, coefficients, centers)
        ctx.sigma, ctx.chunk_size = sigma, chunk_size
        output = torch.zeros_like(x)
        for start in range(0, len(kernels), chunk_size):
            end = start + chunk_size
            output.add_(filter_chunk(x, kernels[start:end], coefficients[start:end], centers, sigma))
        return output / len(kernels)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, kernels, coefficients, centers = ctx.saved_tensors
        gx = torch.zeros_like(x)
        gk, gc = torch.empty_like(kernels), torch.empty_like(coefficients)
        with torch.enable_grad():
            for start in range(0, len(kernels), ctx.chunk_size):
                end = min(start + ctx.chunk_size, len(kernels))
                xr = x.detach().requires_grad_(True)
                kr = kernels[start:end].detach().requires_grad_(True)
                cr = coefficients[start:end].detach().requires_grad_(True)
                output = filter_chunk(xr, kr, cr, centers, ctx.sigma)
                dx, dk, dc = torch.autograd.grad(output, (xr, kr, cr),
                                                grad_output / len(kernels))
                gx.add_(dx)
                gk[start:end], gc[start:end] = dk, dc
        return (gx if ctx.needs_input_grad[0] else None,
                gk if ctx.needs_input_grad[1] else None,
                gc if ctx.needs_input_grad[2] else None, None, None, None)


class RBFRefiner(nn.Module):
    def __init__(self, filters=48, limit=1.0, chunk_size=16):
        super().__init__()
        if filters < 1 or chunk_size < 1 or not math.isfinite(limit) or limit <= 0:
            raise ValueError('Need positive filters, chunk_size and finite RBF limit')
        self.kernels = nn.Parameter(torch.empty(filters, 2, 11, 11))
        self.coefficients = nn.Parameter(torch.empty(filters, 31))
        self.register_buffer('centers', torch.linspace(-limit, limit, 31))
        self.sigma = 2 * limit / 30
        self.chunk_size = chunk_size
        nn.init.normal_(self.kernels, std=1 / math.sqrt(121))
        with torch.no_grad():
            self.coefficients.copy_(.04 * self.centers.expand(filters, -1))
        self.project_parameters_()

    @torch.no_grad()
    def project_parameters_(self):
        # A complex filter's spatial mean vanishes in both real/imag planes;
        # its joint complex L2 norm is constrained to the unit ball.
        self.kernels.sub_(self.kernels.mean(dim=(-2, -1), keepdim=True))
        norm = self.kernels.square().sum(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1)
        self.kernels.div_(norm)

    def forward(self, x):
        return _StreamingRegularizer.apply(x, self.kernels, self.coefficients,
                                           self.centers, self.sigma, self.chunk_size)

    def reference_forward(self, x):
        """Small-fixture reference, retaining standard PyTorch's complete graph."""
        return filter_chunk(x, self.kernels, self.coefficients, self.centers, self.sigma) / len(self.kernels)

    def potential(self, x):
        """Scalar energy whose image gradient equals this zero-boundary refiner."""
        response = F.conv2d(x, self.kernels, padding=5)
        integral = (self.sigma * math.sqrt(math.pi / 2) *
                    torch.erf((response.unsqueeze(-1) - self.centers) / (math.sqrt(2) * self.sigma)))
        return (integral * self.coefficients[None, :, None, None, :]).sum() / len(self.kernels)
