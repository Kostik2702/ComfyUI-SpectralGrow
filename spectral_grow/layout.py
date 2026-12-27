"""How the sampler's latent is laid out: a plain image, or the MiniMax H3 pack of a video and its audio in one flat tensor.

A layout answers the questions the growth asks: the full size, a smaller size, the start noise at a size, the state after a
growth. For the pack only the height and width of the video change; frames and audio keep their length.
"""
import contextlib

import comfy.conds
import comfy.latent_formats
import comfy.model_patcher
import comfy.utils

from . import spectral


class Image:
    def __init__(self, noise, pack):
        self.full, self.pack = tuple(noise.shape[-2:]), pack

    def small_size(self, scale):
        return self._round(scale, 1)

    def _round(self, scale, multiple):
        if scale == 1.0:
            return self.full
        return tuple(max(multiple, round(n * scale / multiple) * multiple) for n in self.full)

    def low_band(self, noise, size):
        return spectral.low_band(noise, size, self.pack)

    def expand(self, state, answer, sigma, noise, old_size, size):
        """The state at ``size`` and its sigma. ``answer`` is the model's last denoised answer at ``old_size``."""
        return spectral.expand(state, sigma, noise, self.pack)

    def preview(self, x, size):
        return x

    def options(self, model_options, schedule):
        return model_options

    def at_size(self, guider, size):
        """Context in which the guider's model expects a latent of ``size``."""
        return contextlib.nullcontext()


class H3Video(Image):
    PATCH = 2  # the DiT reads 2x2 patches, an odd side would be padded

    def __init__(self, noise, shapes):
        self.shapes, self.full, self.pack = [tuple(s) for s in shapes], tuple(shapes[0][-2:]), 1

    def small_size(self, scale):
        return self._round(scale, self.PATCH)

    def shapes_at(self, size):
        return [self.shapes[0][:-2] + tuple(size)] + self.shapes[1:]

    def _split(self, x, size):
        return comfy.utils.unpack_latents(x, self.shapes_at(size))

    @staticmethod
    def _join(streams):
        return comfy.utils.pack_latents(streams)[0]

    def low_band(self, noise, size):
        video, audio = self._split(noise, self.full)
        return self._join([spectral.low_band(video, size, 1).to(noise), audio])

    def expand(self, state, answer, sigma, noise, old_size, size):
        video, audio = self._split(state, old_size)
        clean = self._split(answer, old_size)[1].to(audio)
        video, aligned = spectral.expand(video, sigma, self._split(noise, size)[0], 1)
        # Both streams share one sigma, so the audio goes back up with the picture: along the line through the answer and
        # the noise already in the state. Fresh noise would throw away part of the sound decided so far.
        own_noise = (audio - (1.0 - sigma) * clean) / sigma
        return self._join([video.to(audio), (1.0 - aligned) * clean + aligned * own_noise]), aligned

    def preview(self, x, size):
        """ComfyUI cuts what the callback gets by the full shapes."""
        if tuple(size) == self.full:
            return x
        video, audio = self._split(x, size)
        return self._join([spectral.resize(video, self.full, 1).to(audio), audio])

    def options(self, model_options, schedule):
        """The heads of a PDD checkpoint or LoRA are picked by the place of sigma in this schedule."""
        options = comfy.model_patcher.create_model_options_clone(model_options)
        options.setdefault("transformer_options", {})["sample_sigmas"] = schedule
        return options

    @contextlib.contextmanager
    def at_size(self, guider, size):
        shapes, conds, model = self.shapes_at(size), guider.conds, guider.inner_model
        old_shapes = model.latent_shapes

        def resized(entry):
            if "latent_shapes" not in entry.get("model_conds", {}):
                return entry
            return dict(entry, model_conds=dict(entry["model_conds"], latent_shapes=comfy.conds.CONDConstant(shapes)))
        try:
            # the model builds a new token layout by itself when the shapes differ from the prepared one
            guider.conds = {k: [resized(c) for c in entries] for k, entries in conds.items()}
            model.latent_shapes = shapes
            yield
        finally:
            guider.conds, model.latent_shapes = conds, old_shapes


def find(guider, noise, pack):
    """The layout of this run, or ``None`` when the latent is of another kind."""
    if noise.ndim == 4:
        return Image(noise, pack)
    model = guider.inner_model
    shapes, h3 = getattr(model, "latent_shapes", None), getattr(comfy.latent_formats, "MiniMaxH3AV", None)
    if h3 is not None and isinstance(model.latent_format, h3) and shapes is not None and len(shapes) == 2 and len(shapes[0]) == 5:
        return H3Video(noise, shapes)
    return None
