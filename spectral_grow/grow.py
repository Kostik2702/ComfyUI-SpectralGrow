"""A ``SAMPLER_SAMPLE`` wrapper: the first steps on a smaller latent, the last ones at full size. The latent grows once at a
chosen sigma (fixed), or step by step with the detail this very image turns out to have (auto, see ``trace``).

It sits on the MODEL, so every node that samples through ComfyUI's CFGGuider uses it (KSampler, KSamplerAdvanced,
SamplerCustomAdvanced), with the sampler and the scheduler chosen there. The number of steps does not change, except that
an active renoise adds one full-size step (the progress total goes up by one at that step). A run it cannot speed up
safely goes through unchanged, with a warning.
"""
import logging
import math
import os

import torch

import comfy.latent_formats
import comfy.model_patcher
import comfy.model_sampling
import comfy.patcher_extension
import comfy.utils

from . import layout as layouts, spectral, trace

log = logging.getLogger("SpectralGrow")

SIDE_STEPS = 16  # auto mode grows in sixteenths of the full side
GLIDE_STEPS = 16  # "auto" tail glides from this many steps on
# a late growth on a smooth scene leaves the edge drawn on the small latent beside the new one; one more full-size step
# from this sigma redraws it (measured on MOSS-Image at 25 steps)
AUTO_RENOISE = 0.9
LAST_SIGMA = 0.03  # a last step from here or below only repeats the answer a second-order sampler has just had


# latent format -> (token patch folded into the channels, statistics of the auto mode, resize map). Looked up by name: an
# older ComfyUI lacks some of them.
LATENTS = {"Flux2": (2, "flux2", None), "QwenImage21": (1, None, "qwen21")}


def latent_kind(latent_format):
    """(pack, name of the statistics, name of the resize map) of a latent format; ``None`` where it has none."""
    for name, kind in LATENTS.items():
        cls = getattr(comfy.latent_formats, name, None)
        if cls is not None and isinstance(latent_format, cls):
            return kind
    return 1, None, None


MAP_SIDE = 0.5  # the resize map is fitted for this side only
# auto mode with a resize map: one jump at the first step at or below this sigma, then AUTO_RENOISE at any number of steps
# (measured on Qwen-Image 2.1: without the renoise the small latent shows through, with a turbo LoRA too)
MAP_SIGMA = 0.68


def load_map(name):
    """The resize map of a latent format as (weight, bias), or ``None``. The VAE latent of a half-size image is not the
    half-size latent: for Qwen-Image 2.1 the difference is 91 % of the variance, and the full-size model leaves that wrong
    structure in the picture as ghost contours. A 3x3 convolution fitted on calibration frames brings it to 39 % (held-out
    frames)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "map_%s.safetensors" % name)
    if not os.path.exists(path):
        return None
    table = comfy.utils.load_torch_file(path)
    return table["weight"], table["bias"]


def remap(state, x0, sigma, resize_map):
    """Replace the clean part of a small flow state, estimated by ``x0``, with its image under the resize map."""
    weight, bias = (t.to(x0.device, torch.float32) for t in resize_map)
    z = torch.nn.functional.pad(x0.float(), (weight.shape[-1] // 2,) * 4, mode="replicate")
    return state + ((1.0 - sigma) * (torch.nn.functional.conv2d(z, weight, bias) - x0)).to(state)


def without_prefix_cache(model_options):
    """A copy of ``model_options`` that keeps Qwen-Image 2.1 off ComfyUI's fallback prompt cache (PoseBranchCache, used without
    dynamic VRAM or when a node sets its device). That one compares tensors with ``list.remove`` and raises as soon as a run
    brings a second latent size or batch size. The prompt is then computed on every step. The dynamic VRAM cache is chosen
    before the sampler starts, copes with both, and stays on."""
    options = comfy.model_patcher.create_model_options_clone(model_options)
    transformer = options.setdefault("transformer_options", {})
    transformer["qwen_image21_cache"] = dict(transformer.get("qwen_image21_cache", {}), device="off")
    return options


def switch_index(sigmas, threshold):
    """Index of the first sigma at or below ``threshold`` (the last one, zero, does not count); ``None`` if there is none."""
    for i in range(1, len(sigmas) - 1):
        if float(sigmas[i]) <= threshold + 1e-6:
            return i
    return None


def _blocker(guider, sigmas, layout, denoise_mask, model_options):
    """Why this run has to stay a stock run, or ``None``."""
    sampling = guider.inner_model.model_sampling
    if not isinstance(sampling, comfy.model_sampling.CONST) or getattr(sampling, "noise_scale", 1.0) != 1.0:
        return "the model is not a plain flow-matching model"
    if layout is None:
        return "the latent is neither an image nor a MiniMax H3 video"
    if float(sigmas[0]) < 0.999:
        return "the run does not start from pure noise (denoise below 1 or a later start step)"
    if denoise_mask is not None:
        return "the latent has a noise mask"
    if isinstance(layout, layouts.H3Video) and model_options.get("context_handler") is not None:
        return "context windows cut the latent at its full size"
    for entries in guider.conds.values():
        for c in entries:
            if "c_concat" in c.get("model_conds", {}) or any(c.get(k) is not None for k in ("control", "area", "mask", "gligen")):
                return "the conditioning is tied to the full latent size (control, area, mask or concat)"
            payload = getattr(c.get("model_conds", {}).get("minimax_payload"), "cond", None) or {}
            if payload.get("keyframes"):
                return "the first, last or guide frames are tied to the full latent size"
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


def negative_skipper(cfg_until, skipped):
    """A CALC_COND_BATCH wrapper: below sigma ``cfg_until`` the negative prompt is not computed, the conditional answer
    stands in for it (the same as CFG 1). Only a call of exactly two conds with both of them in it; a dual-CFG guider's three
    conds and the one-cond calls of other guiders pass through, and so does the call of Skip Layer Guidance that has only the
    negative. Everything that reads the real negative answer is left alone too: the samplers that set
    ``disable_cfg1_optimization`` (the *_cfg_pp ones need it at CFG 1 as well) and any pre-CFG function (APG with momentum
    adds a running average of the guidance). ``skipped[0]`` counts the calls where it fired."""
    def wrapper(executor, model, conds, x_in, timestep, model_options):
        needs_negative = model_options.get("disable_cfg1_optimization") or model_options.get("sampler_pre_cfg_function")
        if (len(conds) != 2 or conds[0] is None or conds[1] is None or needs_negative
                or float(timestep.max()) >= cfg_until - 1e-6):
            return executor(model, conds, x_in, timestep, model_options)
        skipped[0] += 1
        out = executor(model, [conds[0], None], x_in, timestep, model_options)
        return [out[0], out[0]]
    return wrapper


def skipped_note(count):
    return ", negative prompt skipped in %d calls" % count if count else ""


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


def position(schedule, sigma):
    """Fractional index of ``sigma`` in a decreasing ``schedule``, linear between its nodes."""
    if sigma >= schedule[0]:
        return 0.0
    for k in range(len(schedule) - 1):
        if schedule[k] >= sigma >= schedule[k + 1]:
            span = schedule[k] - schedule[k + 1]
            return k + (schedule[k] - sigma) / span if span > 0 else float(k)  # some schedulers round to equal sigmas
    return float(len(schedule) - 1)


def sigma_at(schedule, place):
    k = max(0, min(int(math.floor(place)), len(schedule) - 2))
    return schedule[k] + (schedule[k + 1] - schedule[k]) * (place - k)


def glide(schedule, sigma, aligned, remaining):
    """The sigmas of ``remaining`` after a growth. The growth lifts the step that started at ``sigma`` up to ``aligned``,
    which leaves a gap of ``place - start`` scheduler steps in front of the first full-size step. The node j of n moves
    down by that gap times (1 - j/n)^2: the gap is spread over all the steps left and the final zero stays at zero. A step at
    or below LAST_SIGMA stays too: moving it up would cost the call a two-call sampler saves there."""
    n = len(remaining)
    gap = position(schedule, sigma) - position(schedule, aligned)
    if gap <= 0:
        return remaining
    places = [position(schedule, s) - gap * (1.0 - (j + 1) / n) ** 2 for j, s in enumerate(remaining)]
    return [sigma_at(schedule, q) if s > LAST_SIGMA else s for q, s in zip(places, remaining)]


def make_wrapper(scale, switch_sigma, mode="fixed", tolerance=0.01, stats=None, early_substeps=1, tail="auto", renoise=0.0,
                 cfg_until=0.0):
    """``early_substeps`` cuts the steps on the first, small latent; they cost little and decide composition and face.
    ``tail``: "keep" leaves the steps after a growth where the scheduler put them, "shifted" moves them up by the same
    ratio as the sigma of the growth, so the first large step is not longer than the others. "glide" spreads the gap the
    growth leaves in the schedule over all the steps after it. "auto" glides from GLIDE_STEPS steps on and keeps below.
    ``renoise``: the state that has just reached full size goes back up to this sigma and gets one more full-size step.
    0 = off, a negative value = auto: AUTO_RENOISE from GLIDE_STEPS steps on, off with fewer (turbo schedules).
    ``cfg_until``: at full size, below this sigma the negative prompt is not computed (0 = always). The stage gets its own
    copy of the model options for the wrapper that does it, so the MODEL and the caller's dicts never see it."""
    def wrapper(executor, guider, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        def stock(reason):
            log.warning("[SpectralGrow] stock run: %s", reason)
            return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)

        pack, calibration, map_name = latent_kind(guider.inner_model.latent_format)
        layout = layouts.find(guider, noise, pack)
        reason = _blocker(guider, sigmas, layout, denoise_mask, extra_args.get("model_options", {}))
        if reason:
            return stock(reason)
        full = layout.full
        if layout.small_size(scale) == full:
            return stock("the small size equals the full size")
        if map_name == "qwen21":
            run_args = dict(extra_args, model_options=without_prefix_cache(extra_args.get("model_options", {})))
        else:
            run_args = extra_args

        auto = mode == "auto"
        table = (stats or trace.load_stats(calibration)) if auto and calibration else None
        resize_map = load_map(map_name) if map_name else None
        mapped = auto and resize_map is not None
        if auto and table is None and not mapped:
            log.warning("[SpectralGrow] auto mode is calibrated for Flux 2 and Qwen-Image 2.1 latents only, using switch_sigma %.3f", switch_sigma)
        if mapped and abs(scale - MAP_SIDE) > 0.01:
            log.info("[SpectralGrow] auto mode: this model always starts at %.2f of the full side, scale %.2f is not used",
                     MAP_SIDE, scale)
        if table is not None and scale < table.sides[0] - 1e-6:
            log.info("[SpectralGrow] auto mode: the first latent is never smaller than %.2f of the full side, "
                     "scale %.2f is raised to it", table.sides[0], scale)
        if table is not None:
            if len(sigmas) < 4:
                return stock("auto mode needs at least 3 steps")
            policy = auto_policy(table, tolerance, pack)
        else:
            threshold = MAP_SIGMA if mapped else switch_sigma
            if switch_index(sigmas, threshold) is None:
                return stock("no step of this schedule is at or below %s %.3f" % ("sigma" if mapped else "switch_sigma", threshold))
            policy = fixed_policy(threshold)

        later = [float(s) for s in sigmas]  # the steps as they are once the latent has grown
        original = list(later)
        # turbo models are distilled for the sigmas of their short schedule, so those stay; a long one loses several steps in one
        gliding = tail == "glide" or (tail == "auto" and len(original) - 1 >= GLIDE_STEPS)
        back_to = (AUTO_RENOISE if len(original) - 1 >= GLIDE_STEPS or resize_map is not None else 0.0) if renoise < 0 else renoise
        schedule = split_steps(later, early_substeps) if early_substeps > 1 else list(later)
        side = max(scale, table.sides[0]) if table is not None else MAP_SIDE if mapped else scale
        if resize_map is not None and abs(side - MAP_SIDE) > 0.01:
            log.warning("[SpectralGrow] scale %.2f: the correction for this model exists for %.2f only, expect ghost contours",
                        side, MAP_SIDE)
            resize_map = None
        size, done, stage, per_step = layout.small_size(side), 0, 0, None
        stage_noise = layout.low_band(noise, size)
        latent = torch.zeros_like(stage_noise)
        path, skipped = ["%dx%d" % size], [0]
        while True:
            last = schedule[-2] if size == full and schedule[-1] == 0 and schedule[-2] <= LAST_SIGMA else None
            guard, grow_to = _Stage(guider, per_step, last), []

            def step_callback(i, x0, x, _total, done=done, schedule=schedule, side=side, size=size, guard=guard,
                              grow_to=grow_to, own=frozenset(later), final=later[-2]):
                guard.step_started()
                if callback is not None:
                    callback(done + i, layout.preview(x0, size), layout.preview(x, size), done + len(schedule) - 1)
                # never at a substep: that would add a step on a larger latent
                if size != full and not grow_to and schedule[i + 1] > 0 and schedule[i + 1] in own:
                    last_chance = schedule[i + 1] <= final + 1e-6
                    target = 1.0 if last_chance else policy(x, x0, schedule[i], schedule[i + 1], side)
                    if target > side and layout.small_size(target) != size:
                        grow_to.extend((i + 1, target, x0))
                        guard.arm(schedule[i + 1])

            args = dict(run_args)
            if args.get("seed") is not None:
                args["seed"] += stage  # a stochastic sampler must not repeat the noise of an earlier stage
            if size == full and cfg_until > 0:
                args["model_options"] = comfy.model_patcher.create_model_options_clone(run_args.get("model_options", {}))
                comfy.patcher_extension.add_wrapper_with_key(
                    comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, "spectral_grow", negative_skipper(cfg_until, skipped),
                    args["model_options"], is_model_options=True)
            stage_sigmas = sigmas.new_tensor(schedule)
            args["model_options"] = layout.options(args.get("model_options", {}), stage_sigmas)
            try:
                with layout.at_size(guider, size):
                    out = executor(guard, stage_sigmas, args, step_callback, stage_noise, latent, None, disable_pbar)
            except _Done as signal:
                if callback is not None:
                    total = done + len(schedule) - 1
                    callback(total - 1, signal.x0, signal.x0, total)
                log.info("[SpectralGrow] %s, last call saved%s", " -> ".join(path), skipped_note(skipped[0]))
                return signal.x0
            except _Grow as signal:
                state = signal.x
            else:
                if size != full:
                    return stock("this sampler never stopped at a step of the schedule, the fast run is discarded")
                log.info("[SpectralGrow] %s%s", " -> ".join(path), skipped_note(skipped[0]))
                return out

            index, side, answer = grow_to
            sigma, old_size, per_step = schedule[index], size, guard.per_step
            done += index
            stage += 1
            size = layout.small_size(side)
            stage_noise = noise if size == full else layout.low_band(noise, size)
            if resize_map is not None:
                state = remap(state, answer, sigma, resize_map)
            state, aligned = layout.expand(state, answer, sigma, stage_noise, old_size, size)
            path.append("%dx%d at step %d (sigma %.3f -> %.3f)" % (size + (done + 1, sigma, aligned)))
            remaining = [s for s in later if s < sigma - 1e-6]
            if tail == "shifted":
                ratio = math.sqrt(size[0] * size[1] / (old_size[0] * old_size[1]))
                remaining = [spectral.aligned_sigma(s, ratio) for s in remaining]
            elif gliding:
                remaining = glide(original, sigma, aligned, remaining)
            later = schedule = [aligned] + remaining
            if size == full and back_to > aligned + 1e-3:
                # a CPU generator of its own: neither the start noise nor the sampler's noise may come back here
                generator = torch.Generator().manual_seed(((args.get("seed") or 0) + 0x5EED) % 2 ** 64)
                fresh = torch.randn(state.shape, generator=generator, dtype=torch.float32).to(state)
                state = spectral.renoise(state, aligned, back_to, fresh)
                later = schedule = [back_to] + schedule
                path.append("back to sigma %.3f" % back_to)
                aligned = back_to
            # KSAMPLER starts from s*noise + (1-s)*latent: give it the latent that makes this equal to the expanded state
            latent = (state - aligned * stage_noise) / (1.0 - aligned)

    return wrapper
