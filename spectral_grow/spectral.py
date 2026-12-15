"""Latent resizing in the DCT domain, and the flow state expansion of "Spectral Tracing" (arXiv 2612.12113, Eq. S1).

``pack`` is the token patch side folded into the channels: the Flux 2 VAE gives 128 channels = 32 channels x 2 x 2, and the
spectrum only makes sense on the unfolded 32-channel grid. Sizes are always those of the packed latent.
"""
import functools
import math

import torch


def unpack(z, pack):
    """(b, c*p*p, h, w) -> (b, c, h*p, w*p), in the channel order of the Flux 2 VAE."""
    return z if pack == 1 else torch.nn.functional.pixel_shuffle(z, pack)


def repack(z, pack):
    return z if pack == 1 else torch.nn.functional.pixel_unshuffle(z, pack)


@functools.lru_cache(maxsize=16)
def _dct_matrix(n):
    """Orthonormal DCT-II matrix: rows are frequencies."""
    k = torch.arange(n, dtype=torch.float64)
    m = torch.cos(math.pi * k[:, None] * (2 * k[None] + 1) / (2 * n)) * math.sqrt(2.0 / n)
    m[0] /= math.sqrt(2.0)
    return m


def _matrices(z):
    return tuple(_dct_matrix(n).to(z.device, torch.float32) for n in z.shape[-2:])


def dct2(z):
    rows, cols = _matrices(z)
    return rows @ z.float() @ cols.T


def idct2(c):
    rows, cols = _matrices(c)
    return rows.T @ c @ cols


def _refit(z, size, pack, fill=None):
    """Copy the shared low band of ``z`` into a latent of ``size``; the rest is ``fill``'s own band, or zero."""
    src = dct2(unpack(z, pack))
    h, w = size[0] * pack, size[1] * pack
    out = src.new_zeros(src.shape[:-2] + (h, w)) if fill is None else dct2(unpack(fill, pack))
    h, w = min(h, src.shape[-2]), min(w, src.shape[-1])
    out[..., :h, :w] = src[..., :h, :w]
    return repack(idct2(out), pack)


def low_band(noise, size, pack):
    """The low band of a white noise draw as a smaller latent; it stays white with unit variance."""
    return _refit(noise, size, pack)


def resize(z, size, pack):
    """Resize an image latent and keep its values (a flat latent stays flat)."""
    ratio = math.sqrt(size[0] * size[1] / (z.shape[-2] * z.shape[-1]))
    return _refit(z, size, pack) * ratio


def aligned_sigma(sigma, ratio):
    return ratio * sigma / (1.0 + (ratio - 1.0) * sigma)


def renoise(state, sigma, target, noise):
    """Take a flow state back up to the sigma ``target`` with fresh unit ``noise``, independent of the noise already in it."""
    keep = (1.0 - target) / (1.0 - sigma)
    return state * keep + noise * math.sqrt(target ** 2 - (keep * sigma) ** 2)


def expand(state, sigma, noise, pack):
    """Grow a flow state ``(1-s)x0 + s*noise`` to the size of ``noise``. Returns the larger state and its sigma."""
    size = noise.shape[-2:]
    ratio = math.sqrt(size[0] * size[1] / (state.shape[-2] * state.shape[-1]))
    big = _refit(state, size, pack, fill=noise * sigma)
    return big * (ratio / (1.0 + (ratio - 1.0) * sigma)), aligned_sigma(sigma, ratio)
