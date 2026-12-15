"""A ``SAMPLER_SAMPLE`` wrapper: the first steps on a smaller latent, the last ones at full size. The latent grows once at a
chosen sigma (fixed), or step by step with the detail this very image turns out to have (auto, see ``trace``).

It sits on the MODEL, so every node that samples through ComfyUI's CFGGuider uses it (KSampler, KSamplerAdvanced,
SamplerCustomAdvanced), with the sampler and the scheduler chosen there. The number of steps does not change. A run it
cannot speed up safely goes through unchanged, with a warning.
"""
import logging
import math

import torch

import comfy.latent_formats
import comfy.model_sampling

from . import spectral, trace

log = logging.getLogger("SpectralGrow")

SIDE_STEPS = 16  # auto mode grows in sixteenths of the full side
LAST_SIGMA = 0.03  # a last step from here or below only repeats the answer a second-order sampler has just had


def switch_index(sigmas, threshold):
    """Index of the first sigma at or below ``threshold`` (the last one, zero, does not count); ``None`` if there is none."""
    for i in range(1, len(sigmas) - 1):
        if float(sigmas[i]) <= threshold + 1e-6:
            return i
    return None


def small_size(size, scale):
    return tuple(max(1, round(n * scale)) for n in size)


def _blocker(guider, sigmas, noise, denoise_mask):
    """Why this run has to stay a stock run, or ``None``."""
    sampling = guider.inner_model.model_sampling
    if not isinstance(sampling, comfy.model_sampling.CONST) or getattr(sampling, "noise_scale", 1.0) != 1.0:
        return "the model is not a plain flow-matching model"
    if noise.ndim != 4:
        return "the latent is not an image latent"
    if float(sigmas[0]) < 0.999:
        return "the run does not start from pure noise (denoise below 1 or a later start step)"
    if denoise_mask is not None:
        return "the latent has a noise mask"
    for entries in guider.conds.values():
        for c in entries:
            if "c_concat" in c.get("model_conds", {}) or any(c.get(k) is not None for k in ("control", "area", "mask", "gligen")):
                return "the conditioning is tied to the full latent size (control, area, mask or concat)"
    return None


class _Grow(Exception):
    """Raised at the first model call of a step to leave the sampler: the latent has to grow before this step."""

    def __init__(self, x):
        super().__init__("grow")
        self.x = x


class _Done(Exception):
    """Raised instead of the last model call, when the model has already answered at that sigma."""

    def __init__(self, x0):
        super().__init__("done")
        self.x0 = x0


class _Stage:
    """The guider as the sampler of one stage sees it. Once armed, it stops the sampler at the first model call of the step
    that starts at the given sigma.

    A second-order sampler may call the model at that sigma to correct the step before it, so the calls are counted:
    ``per_step`` is the number of model calls per step, measured between two callbacks and kept across stages.

    ``last``: sigma of a nearly noiseless last step. Such a sampler has already called the model there to finish the step
    before; that answer is the result, and the second call at the same sigma is not made.
    """

    def __init__(self, guider, per_step, last=None):
        self._guider, self._sigma, self._last, self._answer = guider, None, last, None
        self.per_step, self._calls, self._seen_callback = per_step, 0, False

    def step_started(self):
        """The sampler has its first answer for a step (it runs the callback there)."""
        if self._seen_callback:
            self.per_step = self._calls
        self._seen_callback, self._calls = True, 0

    def arm(self, sigma):
        self._sigma = sigma

    def __getattr__(self, name):
        return getattr(self._guider, name)

    def __call__(self, x, sigma, *args, **kwargs):
        at_sigma = self._sigma is not None and abs(float(sigma.max()) - self._sigma) <= 1e-4 * self._sigma
        if at_sigma and self._calls >= (self.per_step or 1) - 1:
            raise _Grow(x)
        self._calls += 1
        if self._last is None or abs(float(sigma.max()) - self._last) > 1e-4 * self._last:
            return self._guider(x, sigma, *args, **kwargs)
        if self._answer is not None:
            raise _Done(self._answer)
        self._answer = self._guider(x, sigma, *args, **kwargs)
        return self._answer


def fixed_policy(threshold):
    """Full size from the first step at or below ``threshold`` on."""
    return lambda x, x0, sigma, next_sigma, side: 1.0 if next_sigma <= threshold + 1e-6 else side


def auto_policy(stats, tolerance, pack):
    """Grow to the estimated spectral frontier of this very sample."""
    def policy(x, x0, sigma, next_sigma, side):
        if sigma > 0.995:  # no signal in the state yet
            return side
        reading = stats.reading(x, x0, sigma, side, pack)
        floor = math.log(trace.noise_floor(next_sigma, tolerance))
        sides = [side] + [k / SIDE_STEPS for k in range(1, SIDE_STEPS + 1) if k / SIDE_STEPS > side + 1e-6]
        for target in sides:
            if stats.infer(reading, side, target) < floor:
                return target
        return 1.0
    return policy


def split_steps(sigmas, parts):
    """Every step but the last cut into ``parts`` equal pieces of sigma."""
    out = []
    for a, b in zip(sigmas[:-2], sigmas[1:-1]):
        out += [a + (b - a) * k / parts for k in range(parts)]
    return out + sigmas[-2:]


def make_wrapper(scale, switch_sigma, mode="fixed", tolerance=0.01, stats=None, early_substeps=1, tail="keep", renoise=0.0):
    """``early_substeps`` cuts the steps on the first, small latent; they cost little and decide composition and face.
    ``tail``: "keep" leaves the steps after a growth where the scheduler put them, "shifted" moves them up by the same
    ratio as the sigma of the growth, so the first large step is not longer than the others.
    ``renoise``: the state that has just reached full size goes back up to this sigma and gets one more full-size step."""
    def wrapper(executor, guider, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        def stock(reason):
            log.warning("[SpectralGrow] stock run: %s", reason)
            return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)

        reason = _blocker(guider, sigmas, noise, denoise_mask)
        if reason:
            return stock(reason)
        full = tuple(noise.shape[-2:])
        if small_size(full, scale) == full:
            return stock("the small size equals the full size")
        pack = 2 if isinstance(guider.inner_model.latent_format, comfy.latent_formats.Flux2) else 1

        auto = mode == "auto"
        table = (stats or trace.load_stats("flux2")) if auto and pack == 2 else None
        if auto and table is None:
            log.warning("[SpectralGrow] auto mode is calibrated for Flux 2 latents only, using switch_sigma %.3f", switch_sigma)
        if table is not None:
            if len(sigmas) < 4:
                return stock("auto mode needs at least 3 steps")
            policy = auto_policy(table, tolerance, pack)
        else:
            if switch_index(sigmas, switch_sigma) is None:
                return stock("no step of this schedule is at or below switch_sigma %.3f" % switch_sigma)
            policy = fixed_policy(switch_sigma)

        later = [float(s) for s in sigmas]  # the steps as they are once the latent has grown
        schedule = split_steps(later, early_substeps) if early_substeps > 1 else list(later)
        side = max(scale, table.sides[0]) if table is not None else scale
        size, done, stage, per_step = small_size(full, side), 0, 0, None
        stage_noise = spectral.low_band(noise, size, pack)
        latent = torch.zeros_like(stage_noise)
        path = ["%dx%d" % size]
        while True:
            last = schedule[-2] if size == full and schedule[-1] == 0 and schedule[-2] <= LAST_SIGMA else None
            guard, grow_to = _Stage(guider, per_step, last), []

            def step_callback(i, x0, x, _total, done=done, schedule=schedule, side=side, size=size, guard=guard,
                              grow_to=grow_to, own=frozenset(later), final=later[-2]):
                guard.step_started()
                if callback is not None:
                    callback(done + i, x0, x, done + len(schedule) - 1)
                # never at a substep: that would add a step on a larger latent
                if size != full and not grow_to and schedule[i + 1] > 0 and schedule[i + 1] in own:
                    last_chance = schedule[i + 1] <= final + 1e-6
                    target = 1.0 if last_chance else policy(x, x0, schedule[i], schedule[i + 1], side)
                    if target > side and small_size(full, target) != size:
                        grow_to.extend((i + 1, target))
                        guard.arm(schedule[i + 1])

            args = dict(extra_args)
            if args.get("seed") is not None:
                args["seed"] += stage  # a stochastic sampler must not repeat the noise of an earlier stage
            try:
                out = executor(guard, sigmas.new_tensor(schedule), args, step_callback, stage_noise, latent, None, disable_pbar)
            except _Done as signal:
                if callback is not None:
                    total = done + len(schedule) - 1
                    callback(total - 1, signal.x0, signal.x0, total)
                log.info("[SpectralGrow] %s, last call saved", " -> ".join(path))
                return signal.x0
            except _Grow as signal:
                state = signal.x
            else:
                if size != full:
                    return stock("this sampler never stopped at a step of the schedule, the fast run is discarded")
                log.info("[SpectralGrow] %s", " -> ".join(path))
                return out

            index, side = grow_to
            sigma, old_size, per_step = schedule[index], size, guard.per_step
            done += index
            stage += 1
            size = small_size(full, side)
            stage_noise = noise if size == full else spectral.low_band(noise, size, pack)
            state, aligned = spectral.expand(state, sigma, stage_noise, pack)
            path.append("%dx%d at step %d (sigma %.3f -> %.3f)" % (size + (done + 1, sigma, aligned)))
            remaining = [s for s in later if s < sigma - 1e-6]
            if tail == "shifted":
                ratio = math.sqrt(size[0] * size[1] / (old_size[0] * old_size[1]))
                remaining = [spectral.aligned_sigma(s, ratio) for s in remaining]
            later = schedule = [aligned] + remaining
            if size == full and renoise > aligned + 1e-3:
                # a CPU generator of its own: neither the start noise nor the sampler's noise may come back here
                generator = torch.Generator().manual_seed((args.get("seed") or 0) + 0x5EED)
                fresh = torch.randn(state.shape, generator=generator, dtype=torch.float32).to(state)
                state = spectral.renoise(state, aligned, renoise, fresh)
                later = schedule = [renoise] + schedule
                path.append("back to sigma %.3f" % renoise)
                aligned = renoise
            # KSAMPLER starts from s*noise + (1-s)*latent: give it the latent that makes this equal to the expanded state
            latent = (state - aligned * stage_noise) / (1.0 - aligned)

    return wrapper
