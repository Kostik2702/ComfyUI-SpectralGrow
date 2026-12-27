"""ComfyUI-SpectralGrow: a MODEL patch that runs the early denoising steps on a smaller latent."""
from .spectral_grow import grow


class SpectralGrow:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 0.95, "step": 0.05,
                                "tooltip": "Side of the early latent relative to the final one. In auto mode the first latent is "
                                           "never smaller than 0.5: a smaller value is raised to it."}),
            "switch_sigma": ("FLOAT", {"default": 0.8, "min": 0.05, "max": 0.99, "step": 0.01,
                                       "tooltip": "The latent grows to full size at the first step whose sigma is at or below "
                                                  "this value. Lower = later = faster, with less time for fine detail."}),
            "enabled": ("BOOLEAN", {"default": True}),
            "mode": (["auto", "fixed"], {"default": "auto", "tooltip": "auto: the latent grows step by step with the detail of "
                                         "this very image (switch_sigma is not used); on Qwen-Image 2.1 one jump at sigma 0.68. "
                                         "fixed: one jump at switch_sigma."}),
            "tolerance": ("FLOAT", {"default": 0.01, "min": 0.005, "max": 0.3, "step": 0.005,
                                    "tooltip": "auto mode: how late the latent may grow. Lower = earlier = slower and safer "
                                               "for small text, hard edges and fine texture. 0.02 and up can leave a halo "
                                               "around edges."}),
            "early_substeps": ("INT", {"default": 1, "min": 1, "max": 4,
                                       "tooltip": "Cuts every step on the small latent into this many. Those steps are cheap and "
                                                  "decide the composition. Leave it at 1: 2 made the skin smoother."}),
            "tail": (["auto", "keep", "glide", "shifted"], {"default": "auto", "tooltip": "auto: glide with 16 steps or more, "
                                           "keep with fewer (turbo models are distilled for their own short schedule). "
                                           "keep: the steps after the growth stay where the scheduler put them. glide: the gap "
                                           "the growth leaves in the schedule is spread over all the steps after it. shifted: "
                                           "they move to higher sigma together with the growth."}),
            "renoise": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 0.98, "step": 0.01,
                                  "tooltip": "Below 0 (-1) = auto: 0.90 with 16 steps or more, off with fewer (Qwen-Image 2.1: "
                                             "always 0.90). 0 = off. Once at "
                                             "full size, go back up to this sigma with fresh noise and do one more full-size "
                                             "step. Redraws the double contour a late growth can leave on a smooth scene."}),
        }, "optional": {
            # optional and last: a prompt saved before this input existed has no value for it and must still validate
            "cfg_until": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                                    "tooltip": "At full size, below this sigma the negative prompt is not computed: the "
                                               "conditional answer alone is the result (the same as CFG 1 there). Saves one "
                                               "model call in two on those steps. 0 = always compute it. No effect at CFG 1. "
                                               "Always computed for the *_cfg_pp samplers and with APG or another pre-CFG "
                                               "function."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/sampling"
    DESCRIPTION = ("Put it between the model (after the LoRAs) and any KSampler. Text-to-image on flow models, "
                   "and MiniMax H3 video from text or references; "
                   "img2img, inpaint and ControlNet runs go through unchanged.")

    def patch(self, model, scale, switch_sigma, enabled, mode="fixed", tolerance=0.01, early_substeps=1,
              tail="auto", renoise=-1.0, cfg_until=0.6):
        if not enabled:
            return (model,)
        import comfy.patcher_extension
        kind = comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE
        patched = model.clone()
        patched.remove_wrappers_with_key(kind, "spectral_grow")  # a second node replaces the first
        patched.add_wrapper_with_key(kind, "spectral_grow", grow.make_wrapper(
            scale, switch_sigma, mode, tolerance, early_substeps=early_substeps, tail=tail, renoise=renoise,
            cfg_until=cfg_until))
        return (patched,)


NODE_CLASS_MAPPINGS = {"SpectralGrow": SpectralGrow}
NODE_DISPLAY_NAME_MAPPINGS = {"SpectralGrow": "Spectral Grow (model patch)"}
