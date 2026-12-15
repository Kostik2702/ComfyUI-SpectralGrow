"""Online estimate of the spectral frontier, after "Spectral Tracing" (arXiv 2612.12113, Eq. 2-7 and S1-S11).

Frequency is a ring index 0..RINGS relative to the Nyquist frequency of the FULL latent, so one table serves every size
and aspect ratio; a latent at ``side`` (its scale, 0..1) holds the rings up to ``side * RINGS``.

Differences from the paper, all because the calibration set is about ten frames and not 600: the slope of the VAE map is
fixed at 1, each covariance has one correlation length instead of one per ring, and the calibration spread of the target
ring is used as a prior (MAP instead of the paper's MLE), so an unclear early reading falls back to the average frame.
"""
import json
import math
import os

import torch

RINGS = 32


def transition_sigma(power, tolerance):
    """The lowest sigma at which a ring of clean power ``power`` may still be pure noise."""
    return 1.0 / (1.0 + math.sqrt(tolerance / (power * (1.0 + power - tolerance))))


def noise_floor(sigma, tolerance):
    """Inverse of ``transition_sigma``: the lowest power that has emerged from the noise at ``sigma``."""
    inv_q = (sigma / (1.0 - sigma)) ** 2
    return 0.5 * (math.sqrt((1.0 - tolerance) ** 2 + 4.0 * tolerance * inv_q) - (1.0 - tolerance))


def _rings(h, w, side, device):
    fy = torch.fft.fftfreq(h, device=device)[:, None]
    fx = torch.fft.fftfreq(w, device=device)[None]
    ring = torch.round(torch.sqrt(fy ** 2 + fx ** 2) * (2.0 * side * RINGS)).long().flatten()
    ring = ring.clamp(max=RINGS + 1)
    # The axes carry the image borders and, at some sizes, a periodic stripe pattern of the model: one line there can
    # outweigh its whole ring, and it says nothing about detail.
    ring.view(h, w)[0] = RINGS + 1
    ring.view(h, w)[:, 0] = RINGS + 1
    return ring


def _ring_means(a, b, side, pack):
    fa = torch.fft.fft2(spectral_unpack(a, pack), norm="ortho")
    fb = fa if b is a else torch.fft.fft2(spectral_unpack(b, pack), norm="ortho")
    product = (fa * fb.conj()).real.mean((0, 1)).flatten()
    ring = _rings(fa.shape[-2], fa.shape[-1], side, product.device)
    count = torch.bincount(ring, minlength=RINGS + 2)[:RINGS + 1]
    total = torch.bincount(ring, product, minlength=RINGS + 2)[:RINGS + 1]
    return (total / count.clamp(min=1)).float().cpu(), (count * fa.shape[0] * fa.shape[1]).float().cpu()


def spectral_unpack(z, pack):
    from . import spectral
    return spectral.unpack(z, pack).float()


def ring_power(z, side, pack):
    """Mean power per coefficient on each ring; white unit noise gives 1."""
    return _ring_means(z, z, side, pack)[0]


def _log_distance():
    logs = torch.log(torch.arange(RINGS + 1).clamp(min=1).float())
    return (logs[:, None] - logs[None]).abs()


def _correlation_length(residuals, rings):
    """Least-squares fit of exp(-|dlog f| / length) to the correlations between rings."""
    r = residuals[:, rings]
    r = (r - r.mean(0)) / r.std(0).clamp(min=1e-6)
    corr = r.T @ r / (r.shape[0] - 1)
    dist = _log_distance()[rings][:, rings]
    grid = torch.logspace(-1.5, 1.5, 61)
    errors = [float(((torch.exp(-dist / g) - corr) ** 2).mean()) for g in grid]
    return float(grid[errors.index(min(errors))])


class Stats:
    """mean, spread: log power of finished full-size latents per ring. shift, map_spread, error: per calibrated side."""

    def __init__(self, mean, spread, length, sides, shift, map_spread, map_length, error):
        self.mean, self.spread, self.length = mean, spread, length
        self.sides, self.shift, self.map_spread, self.map_length, self.error = sides, shift, map_spread, map_length, error

    @classmethod
    def fit(cls, full, sides, error):
        """``full``: (frames, rings) log powers; ``sides``: {side: same}; ``error``: {side: relative round-trip error}."""
        keys = sorted(sides)
        shift, spread, lengths = [], [], []
        for s in keys:
            delta = sides[s] - full
            top = int(s * RINGS)
            mean, sd = delta.mean(0), delta.std(0)
            mean[top + 1:], sd[top + 1:] = mean[top], sd[top]
            shift.append(mean)
            spread.append(sd)
            lengths.append(_correlation_length(delta, list(range(2, top + 1))))
        return cls(full.mean(0), full.std(0), _correlation_length(full, list(range(2, RINGS + 1))), keys,
                   torch.stack(shift), torch.stack(spread), sum(lengths) / len(lengths),
                   torch.stack([error[s] for s in keys]))

    _TENSORS = ("mean", "spread", "shift", "map_spread", "error")

    def to_dict(self):
        out = {k: (v.tolist() if k in self._TENSORS else v) for k, v in vars(self).items()}
        return dict(out, rings=RINGS)

    @classmethod
    def from_dict(cls, d):
        if d["rings"] != RINGS:
            raise ValueError("statistics with %s rings, expected %d" % (d["rings"], RINGS))
        return cls(**{k: (torch.tensor(v) if k in cls._TENSORS else v) for k, v in d.items() if k != "rings"})

    def _at(self, table, side, at_full):
        """Linear interpolation over the calibrated sides; ``at_full`` is the value at side 1."""
        sides = list(self.sides) + [1.0]
        rows = torch.cat([table, at_full[None]])
        side = min(max(side, sides[0]), 1.0)
        j = next(i for i in range(1, len(sides)) if side <= sides[i] + 1e-9)
        w = (side - sides[j - 1]) / (sides[j] - sides[j - 1])
        return rows[j - 1] * (1 - w) + rows[j] * w

    def reading(self, x, x0, sigma, side, pack):
        """What this step says about the rings of the latent: (rings, deviation from the mean frame, variance)."""
        q = ((1.0 - sigma) / sigma) ** 2
        cross, count = _ring_means(x, x0, side, pack)
        cross = cross / (1.0 - sigma)
        power = _ring_means(x0, x0, side, pack)[0]
        expected = self.mean + self._at(self.shift, side, torch.zeros(RINGS + 1))
        clean = torch.exp(expected)
        error = self._at(self.error, side, self.error[-1])
        ok = (q * clean >= error) & (cross > 0) & (torch.arange(RINGS + 1) <= int(side * RINGS) - 1)
        ok[:2] = False
        rings = torch.nonzero(ok).flatten()
        noise = power / (count.clamp(min=1) * q * clean ** 2)
        return rings, (cross.clamp(min=1e-12).log() - expected)[rings], noise[rings]

    def infer(self, reading, side, target):
        """Discounted log power of the finished full-size latent at the frequency ``target`` (0..1)."""
        rings, y, noise = reading
        k = min(RINGS, round(target * RINGS))
        mean, prior = float(self.mean[k]), float(self.spread[k]) ** 2
        if len(rings) == 0 or prior <= 0:
            return mean - prior
        dist = _log_distance()
        sd = self.spread[rings]
        cross = sd * self.spread[k] * torch.exp(-dist[rings, k] / self.length)
        cov = sd[:, None] * sd[None] * torch.exp(-dist[rings][:, rings] / self.length)
        msd = self._at(self.map_spread, side, torch.zeros(RINGS + 1))[rings]
        cov = cov + msd[:, None] * msd[None] * torch.exp(-dist[rings][:, rings] / self.map_length)
        cov = cov + torch.diag(noise + 1e-5)
        gain = torch.linalg.solve(cov.double(), cross.double())
        variance = max(0.0, prior - float(gain @ cross.double()))
        return mean + float(gain @ y.double()) - variance

    def estimate(self, x, x0, sigma, side, target, pack):
        return self.infer(self.reading(x, x0, sigma, side, pack), side, target)


def load_stats(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stats_%s.json" % name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return Stats.from_dict(json.load(f))
