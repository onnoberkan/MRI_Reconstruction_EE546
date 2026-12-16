"""Centered, unitary FFTs and fixed-map multi-coil encoding. Complex64 throughout."""
import hashlib

import numpy as np
import torch


def fft2c(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)),
                                          norm="ortho"), dim=(-2, -1))


def ifft2c(x):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1)),
                                           norm="ortho"), dim=(-2, -1))


def fftnc_np(x, axes, inverse=False):
    operation = np.fft.ifftn if inverse else np.fft.fftn
    return np.fft.fftshift(operation(np.fft.ifftshift(x, axes=axes), axes=axes,
                                    norm="ortho"), axes=axes).astype(np.complex64)


def expand(x, sens):
    """[B,H,W] -> [B,C,H,W]."""
    return fft2c(x[:, None] * sens)


def reduce(k, sens):
    return (ifft2c(k) * sens.conj()).sum(dim=1)


def rss(k):
    return ifft2c(k).abs().square().sum(dim=-3).clamp_min(1e-16).sqrt()


def stable_seed(text, seed=0):
    return int.from_bytes(hashlib.sha256(f"{seed}:{text}".encode()).digest()[:4], "little")


def line_mask(width, acceleration, acs_lines, seed):
    """Exactly round(width/R) columns, including a contiguous ACS region."""
    count = round(width / acceleration)
    if not 0 < acs_lines < count <= width:
        raise ValueError(f"Need 0 < ACS ({acs_lines}) < round(width/R) ({count}) <= {width}")
    start = (width - acs_lines + 1) // 2
    mask = np.zeros(width, dtype=bool)
    mask[start:start + acs_lines] = True
    outside = np.flatnonzero(~mask)
    mask[np.random.default_rng(seed).choice(outside, count - acs_lines, replace=False)] = True
    return mask


def acs_sensitivities(k, acs_lines):
    """Low-resolution complex coil images / RSS. Uses only acquired ACS columns.

    This is a simple, fixed estimate, NOT ESPIRiT or the learned VarNet estimator.
    """
    width = k.shape[-1]
    start = (width - acs_lines + 1) // 2
    low = torch.zeros_like(k)
    low[..., start:start + acs_lines] = k[..., start:start + acs_lines]
    images = ifft2c(low)
    denom = images.abs().square().sum(dim=-3, keepdim=True).sqrt()
    floor = denom.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12) * 1e-6
    sens = images / denom.clamp_min(floor)
    # Define a unit-norm map even at exactly zero-signal background locations.
    fallback = torch.zeros_like(sens)
    fallback.select(-3, 0).fill_(1)
    return torch.where(denom > floor, sens, fallback)
