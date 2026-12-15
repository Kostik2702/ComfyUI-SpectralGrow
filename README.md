<p align="center">
  <img src="assets/hero.webp" alt="Three people repairing a bicycle in a workshop, rendered without the node in 13.0 seconds and with Spectral Grow in 7.4 seconds" width="100%">
</p>

# Spectral Grow for ComfyUI

**One node that makes MOSS-Image with a turbo LoRA sample 1.5 to 1.7 times faster, with the samplers you already use.**

The first denoising steps decide the layout, not the fine detail, so they do not need the full resolution. Spectral Grow runs them on a smaller latent and enlarges it while the sampler is still running.

`1 node` · `KSampler, KSamplerAdvanced, SamplerCustomAdvanced` · `no extra packages` · `37 CPU tests` · [`MIT`](LICENSE)

[Quick start](#quick-start) · [Speed](#speed) · [What it costs](#what-it-costs) · [Settings](#settings) · [How it works](#how-it-works) · [Limits](#limits) · [Development](#development)

<sub>All people shown are fictional. Frames: MOSS-Image SFT with an 8-step turbo LoRA, 8 steps, CFG 1, one RTX 5090. Above: same prompt and seed, 1872 × 1408, `exp_heun_2_x0_sde` / `normal`.</sub>

## Quick start

1. Clone into `custom_nodes` and restart ComfyUI:

   ```sh
   cd ComfyUI/custom_nodes
   git clone https://github.com/Kostik2702/ComfyUI-SpectralGrow
   ```

2. Add **Spectral Grow (model patch)** from `model_patches/sampling`, after the LoRAs and before the sampler:

   ```mermaid
   flowchart LR
     M["Load Diffusion Model"] --> L["LoRAs"] --> S["Spectral Grow"] --> K["KSampler"] --> V["VAE Decode"]
   ```

3. Keep the defaults and generate. The console shows how the latent grew:

   ```
   [SpectralGrow] 44x58 -> 72x95 at step 4 (sigma 0.871 -> 0.917) -> 88x117 at step 5 (sigma 0.791 -> 0.823)
   ```

> [!NOTE]
> The same seed gives a different picture than without the node, because the small latent decides the composition.

## Speed

Sampling time of one image with the default settings:

| Size | Steps | Sampler / scheduler | Without | With | Faster |
|---|---|---|---|---|---|
| 1872 × 1408 | 8 | `euler` / `simple` | 6.7 s | 4.2–4.3 s | 1.6× |
| 1872 × 1408 | 8 | `exp_heun_2_x0_sde` / `normal` | 12.3–13.1 s | 7.3–7.5 s | 1.7× |
| 2048 × 2048 | 8 | `euler` / `simple` | 12.5–12.9 s | 7.0–7.7 s | 1.7× |
| 2048 × 2048 | 12 | `euler` / `simple` | 19.1 s | 11.6 s | 1.6× |
| 1024 × 1536 | 12 | `euler` / `simple` | 5.3 s | 3.5 s | 1.5× |

> [!TIP]
> Try `euler` / `simple` first. `exp_heun_2_x0_sde` calls the model twice per step, so it takes almost twice as long, and in our frames it gave smoother skin and paler hair.

Text encoding, VAE decoding and a hires second pass take as long as before.

## What it costs

**Composition holds up.** In full-length scenes with one, two and three people, poses, clothes and interaction followed the prompt. One of four seeds of the three-person scene came out worse than without the node.

<p align="center"><img src="assets/scenes.webp" alt="A woman walking a greyhound and two people passing a box on a porch, each without the node and with it" width="100%"></p>

**Fine skin grain depends on the sampler.** With `exp_heun_2_x0_sde` it gets weaker: averaged over three portraits after a second pass, the 1–2 px grain measured 458 with the node and 737 without it, and `renoise` at 0.95 brought it back to 533. With `euler` / `simple`, on the one portrait compared, the grain was the same (804 and 802) and pores were slightly softer. That portrait is below.

<p align="center"><img src="assets/skin.webp" alt="Native crops of a freckled face, euler and simple, without the node and with it" width="100%"></p>

> [!TIP]
> Use the node to search for a frame and for most finished images. For a final close-up portrait, set `enabled` to off.

These observations come from batches of up to ten images, not from a large study.

## Settings

| Input | Default | What it does |
|---|---|---|
| `scale` | 0.5 | Side of the first latent relative to the final one. 0.75 was slower and no better. |
| `switch_sigma` | 0.8 | `fixed` mode only: the latent grows at the first step at or below this sigma. |
| `enabled` | on | Off returns the model untouched. |
| `mode` | `auto` | `auto` grows in stages, following the detail of the image being made. `fixed` makes one jump at `switch_sigma`. |
| `tolerance` | 0.01 | `auto` mode only: how late the latent may grow. Higher is faster and leaves halos around edges. |
| `early_substeps` | 1 | Splits the steps on the small latent. 2 made skin smoother, so leave it at 1. |
| `tail` | `keep` | `shifted` moves the steps after the growth to a higher sigma. About 0.3 s faster, slightly less grain. |
| `renoise` | 0 (off) | At full size, goes back up to this sigma and adds one full-size step. |

Where to start:

| Goal | Change from the defaults |
|---|---|
| Most images | none |
| More skin texture, about 1.6 s slower | `renoise` 0.90 |
| The most texture the node can give | `renoise` 0.95, but check small text: it garbled one small sign |
| A final close-up portrait | `enabled` off |

Raising `tolerance` saves another second or so, and smooth edges show the price:

<p align="center"><img src="assets/tolerance.webp" alt="The edge of a white vase enlarged four times at tolerance 0.01, 0.02 and 0.04, with a double contour at 0.04" width="100%"></p>

<sub>Edge of a white vase, enlarged four times: clean at 0.01, a double contour at 0.04. At 0.02 a faint halo showed in other places along the edge.</sub>

## How it works

At high noise levels only the coarse structure of an image stands out from the noise, so a small latent already holds everything the model can use. As the noise falls, finer detail emerges and the latent has to grow.

1. Sampling starts on the low frequencies of the same noise the full-size run would use.
2. After each step, `auto` estimates from the current state how much detail is about to emerge.
3. When the small latent can no longer hold it, the node pauses the sampler between two steps and enlarges the state in the frequency domain. The new band is filled with noise, and sigma is corrected for the new size.
4. The sampler continues with the remaining steps. Multistep samplers lose their history only at that moment.
5. Samplers that call the model twice per step have already seen the last, nearly noiseless sigma of the `normal` scheduler. The node reuses that answer instead of asking again, which saves about 0.9 s. The result differs by 0.3 of 255 on average.

The idea comes from [Spectral Tracing](https://bchao1.github.io/spectral-tracing/) (arXiv 2612.12113). This is an independent implementation written from the paper, not the authors' code. It uses a much smaller calibration set of 11 images; the differences are listed at the top of `spectral_grow/trace.py`.

## Limits

The node speeds up plain text-to-image. These runs pass through unchanged, and the console says why (`stock run: ...`):

- `denoise` below 1 or a later start step, such as a hires second pass
- inpainting with a noise mask
- ControlNet, area, mask and GLIGEN conditioning
- models that are not plain flow matching

`auto` is calibrated for Flux 2 latents, the format MOSS-Image uses. With other latent formats the node falls back to `fixed`.

| | |
|---|---|
| **Tried on the GPU** | MOSS-Image SFT; `euler` and `exp_heun_2_x0_sde`; the three sampler nodes named above |
| **CPU tests only** | `heun`, `exp_heun_2_x0`, `res_multistep`, `dpmpp_2m`, `euler_ancestral`, `er_sde` |
| **Not tried** | FLUX.2, other GPUs, sampling without a turbo LoRA |

## Development

The tests need no GPU and no model files, only the Python that runs ComfyUI. Set `COMFY_ROOT` to the ComfyUI folder if the pack is not inside `custom_nodes`:

```sh
python tests/test_spectral_grow.py
```

| File | Contents |
|---|---|
| `spectral_grow/grow.py` | The sampler wrapper, the growth policies and the reasons to step aside |
| `spectral_grow/spectral.py` | Resizing in the DCT domain, sigma correction, renoise |
| `spectral_grow/trace.py` | The detail estimate behind `auto` |
| `spectral_grow/stats_flux2.json` | Its calibration for Flux 2 latents |
