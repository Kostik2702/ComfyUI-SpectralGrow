<p align="center">
  <img src="assets/hero.webp" alt="Three people repairing a bicycle in a workshop, rendered without the node in 13.0 seconds and with Spectral Grow in 7.4 seconds" width="100%">
</p>

# Spectral Grow for ComfyUI

**One node that makes MOSS-Image sample 1.4 to 1.9 times faster, Qwen-Image 2.1 1.4 to 1.8 times, and MiniMax H3 video about 2 times, using the samplers you already use.**

The first denoising steps decide the layout, not the fine detail, so they do not need the full resolution. Spectral Grow runs them on a smaller latent and enlarges it while the sampler is still running.

`1 node` · `KSampler, KSamplerAdvanced, SamplerCustomAdvanced` · `no extra packages` · `CPU tests` · [`MIT`](LICENSE)

[Quick start](#quick-start) · [Speed](#speed) · [What it costs](#what-it-costs) · [Settings](#settings) · [How it works](#how-it-works) · [Limits](#limits) · [Development](#development)

<sub>All people shown are fictional. Frames: MOSS-Image SFT on one RTX 5090, either with an 8-step turbo LoRA (8 steps, CFG 1) or without one (25 or 50 steps, CFG 2.5 or 3). Above: turbo LoRA, same prompt and seed, 1872 × 1408, `exp_heun_2_x0_sde` / `normal`.</sub>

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

Sampling time of one image with the default settings. With an 8-step turbo LoRA, CFG 1:

| Size | Steps | Sampler / scheduler | Without | With | Faster |
|---|---|---|---|---|---|
| 1872 × 1408 | 8 | `euler` / `simple` | 6.7 s | 4.2–4.3 s | 1.6× |
| 1872 × 1408 | 8 | `exp_heun_2_x0_sde` / `normal` | 12.3–13.1 s | 7.3–7.5 s | 1.7× |
| 2048 × 2048 | 8 | `euler` / `simple` | 12.5–12.9 s | 7.0–7.7 s | 1.7× |
| 2048 × 2048 | 12 | `euler` / `simple` | 19.1 s | 11.6 s | 1.6× |
| 1024 × 1536 | 12 | `euler` / `simple` | 5.3 s | 3.5 s | 1.5× |

> [!TIP]
> Try `euler` / `simple` first. `exp_heun_2_x0_sde` calls the model twice per step, so it takes almost twice as long, and in our frames it gave smoother skin and paler hair.

Without a turbo LoRA, 1536 × 1536:

| Steps | CFG | Sampler / scheduler | Negative prompt | Without | With | Faster |
|---|---|---|---|---|---|---|
| 25 | 2.5 | `er_sde` / `simple` | yes | 35.3–36.9 s | 17.7–19.9 s | 1.9× |
| 50 | 3 | `euler` / `simple` | empty | 52.8 s (three people) | 38.5 s | 1.4× |
| 50 | 3 | `euler` / `simple` | empty | 64.2 s (street) | 37.0 s | 1.7× |

The 25-step row covers 13 frames with the node and 13 without it, in seven scenes. The 50-step rows are single frames. All times are sampling only, without the pauses that let the card cool. 2048 × 2048 without a turbo LoRA was not measured.

Text encoding, VAE decoding and a hires second pass take as long as before.

### Qwen-Image 2.1

`euler` / `simple`, int8 model:

| Size | Steps | CFG | Turbo LoRA | Without | With | Faster |
|---|---|---|---|---|---|---|
| 2048 × 2048 | 25 | 1 | no | 27.6 s | 16.4–18.5 s | 1.5–1.7× |
| 2048 × 2048 | 8 | 1 | yes | 9.0–9.1 s | 6.5–6.7 s | 1.4× |
| 1536 × 1536 | 25 | 2.5 | no | 23.5 s | 13.3 s | 1.8× |

Six frames with the node in the first row, two in the second, one in the third. We saw no ghost contours in the 25-step frames; with the turbo LoRA one shop sign came out misspelled. Below 2048 × 2048 at CFG 1 the gain is small, and simply using 17 steps costs about the same.

### MiniMax H3 video

864 × 480, 124 frames with audio, a Ref2VA int8 checkpoint with an 8-step turbo merged in, `euler` / `simple`, shift 12 / 3, `fixed` mode:

| `switch_sigma` | Without | With | Faster |
|---|---|---|---|
| 0.90 | 21.8–23.1 s | 11.0–11.9 s | 1.9–2.0× |
| 0.80 | 21.8–23.1 s | 9.1–9.7 s | 2.3–2.5× |

Only the height and width of the video grow; frames and audio keep their length. Two scenes on two seeds each, one of them with a reference image. We saw no ghost contours. A speech recognizer read the spoken line the same with and without the node; in one of five clips a few stray words followed it. A 15-second clip took 64 s with the node; it was not timed without it.

## What it costs

**Composition holds up.** In full-length scenes with one, two and three people, poses, clothes and interaction followed the prompt. One of four seeds of the three-person scene came out worse than without the node.

<p align="center"><img src="assets/scenes.webp" alt="A woman walking a greyhound and two people passing a box on a porch, each without the node and with it" width="100%"></p>

**Fine skin grain depends on the sampler.** With `exp_heun_2_x0_sde` it gets weaker: averaged over three portraits after a second pass, the 1–2 px grain measured 458 with the node and 737 without it, and `renoise` at 0.95 brought it back to 533. With `euler` / `simple`, on the one portrait compared, the grain was the same (804 and 802) and pores were slightly softer. That portrait is below.

<p align="center"><img src="assets/skin.webp" alt="Native crops of a freckled face, euler and simple, without the node and with it" width="100%"></p>

> [!TIP]
> Use the node to search for a frame and for most finished images. For a final close-up portrait, set `enabled` to off.

**Without a turbo LoRA** (25 steps) we looked at a vase, three people and a street with a lettered sign, on three seeds each, and at a portrait, a forest, a fabric and a night street on one seed. The sign text was right on all three seeds and there were no double contours. On the one portrait compared, skin with the node looked slightly smoother, with fewer pores and freckles. It is a different face and one seed, so treat it as an observation.

These observations come from batches of up to 13 images, not from a large study.

## Settings

| Input | Default | What it does |
|---|---|---|
| `scale` | 0.5 | Side of the first latent relative to the final one. 0.75 was slower and no better. In `auto` mode the first latent is never smaller than 0.5. |
| `switch_sigma` | 0.8 | `fixed` mode only: the latent grows at the first step at or below this sigma. |
| `enabled` | on | Off returns the model untouched. |
| `mode` | `auto` | `auto` grows in stages, following the detail of the image being made. `fixed` makes one jump at `switch_sigma`. |
| `tolerance` | 0.01 | `auto` mode only: how late the latent may grow. Higher is faster and leaves halos around edges. |
| `early_substeps` | 1 | Splits the steps on the small latent. 2 made skin smoother, so leave it at 1. |
| `tail` | `auto` | What happens to the steps after the growth. `auto` is `glide` with 16 steps or more and `keep` with fewer. `glide` spreads the sigma gap of the growth over all remaining steps. `keep` leaves the steps where the scheduler put them. `shifted` moves them to a higher sigma: on 8-step turbo schedules about 0.3 s faster, slightly less grain. |
| `renoise` | -1 (auto) | At full size, goes back up to this sigma and adds one full-size step. `auto` is 0.90 with 16 steps or more and off with fewer; on Qwen-Image 2.1 it is always 0.90. 0 is off. |
| `cfg_until` | 0.6 | At full size, below this sigma the negative prompt is not computed, which saves time. 0 always computes it. No effect at CFG 1. |

The negative prompt is always computed for the `*_cfg_pp` samplers, for Skip Layer Guidance's own calls, and when a pre-CFG function such as APG is attached.

Skipping the negative prompt on the three-person frame (25 steps): 21.0 s with `cfg_until` 0 and 18.4 s with 0.6, with no visible difference in native crops. That was measured before `renoise` became automatic.

Turbo schedules (CFG 1, under 16 steps) give the same picture as in the previous version: 4 of 4 GPU frames were bit-equal.

Workflows saved with an earlier version keep their saved values, so `tail` `keep` and `renoise` 0 stay. For a long schedule set `tail` to `auto` and `renoise` to -1. They do get `cfg_until` 0.6, which changes the picture slightly at CFG above 1. Set it to 0 to get the old behaviour back.

Where to start:

| Goal | Change from the defaults |
|---|---|
| Most images | none |
| More skin texture on a turbo schedule, about 1.6 s slower | `renoise` 0.90 (long schedules already use it) |
| The most texture the node can give on a turbo schedule | `renoise` 0.95, but check small text: it garbled one small sign |
| A final close-up portrait | `enabled` off |

Raising `tolerance` saves another second or so, and smooth edges show the price:

<p align="center"><img src="assets/tolerance.webp" alt="The edge of a white vase enlarged four times at tolerance 0.01, 0.02 and 0.04, with a double contour at 0.04" width="100%"></p>

<sub>Edge of a white vase, enlarged four times: clean at 0.01, a double contour at 0.04. At 0.02 a faint halo showed in other places along the edge.</sub>

## How it works

At high noise levels only the coarse structure of an image stands out from the noise, so a small latent already holds everything the model can use. As the noise falls, finer detail emerges and the latent has to grow.

1. Sampling starts on the low frequencies of the same noise the full-size run would use.
2. After each step, `auto` estimates from the current state how much detail is about to emerge.
3. When the small latent can no longer hold it, the node pauses the sampler between two steps and enlarges the state in the frequency domain. The new band is filled with noise, and sigma is corrected for the new size.
4. The sampler continues with the remaining steps. After the growth sigma goes up, so the next step would have to cross a larger gap. With 16 steps or more (`tail` `auto`) that gap is spread over all the steps that are left. On a 25-step schedule one step covered about five scheduler steps without this, and small lettering broke in `fixed` mode. With fewer steps the steps stay where the scheduler put them. Multistep samplers lose their history only at that moment.
   Growing late can leave a double contour on a smooth scene, as on the white vase. One more full-size step from sigma 0.9 (`renoise`) redraws it, for about 1 s.
5. Samplers that call the model twice per step have already seen the last, nearly noiseless sigma of the `normal` scheduler. The node reuses that answer instead of asking again, which saves about 0.9 s. The result differs by 0.3 of 255 on average.

**Qwen-Image 2.1** needs one more thing. Its VAE latent of a half-size image differs from the half-size latent by 91 % of the variance, and that wrong structure stayed in the picture as ghost contours. The node corrects the small latent with a 3 × 3 convolution, fitted on 12 frames, before it grows; on frames left out of the fit the difference drops to 39 %.

The idea comes from [Spectral Tracing](https://bchao1.github.io/spectral-tracing/) (arXiv 2612.12113). This is an independent implementation written from the paper, not the authors' code. It uses a much smaller calibration set of 11 images; the differences are listed at the top of `spectral_grow/trace.py`.

## Limits

The node speeds up plain text-to-image, and MiniMax H3 video from text or references. These runs pass through unchanged, and the console says why (`stock run: ...`):

- `denoise` below 1 or a later start step, such as a hires second pass
- inpainting with a noise mask
- ControlNet, area, mask and GLIGEN conditioning
- models that are not plain flow matching
- MiniMax H3 with first, last or guide frames, or with context windows
- other video models

`auto` follows the image on Flux 2 latents, the format MOSS-Image uses. On Qwen-Image 2.1 it makes one jump from half size at sigma 0.68 and always uses `renoise` 0.90; `scale`, `switch_sigma` and `tolerance` have no effect there. With other latent formats, MiniMax H3 among them, the node falls back to `fixed`.

| | |
|---|---|
| **Tried on the GPU** | MOSS-Image SFT, with and without a turbo LoRA; `euler`, `exp_heun_2_x0_sde` and `er_sde`; the three sampler nodes named above. Qwen-Image 2.1 with `euler` and `KSampler`, with and without a turbo LoRA. MiniMax H3 Ref2VA with `euler` (8 steps) and one clip with `res_multistep` (20 steps) |
| **CPU tests only** | `heun`, `exp_heun_2_x0`, `dpmpp_2m`, `euler_ancestral` |
| **Not tried** | FLUX.2, MiniMax H3 above 864 × 480 or with video and audio references, other GPUs, 2048 × 2048 without a turbo LoRA |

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
| `spectral_grow/map_qwen21.safetensors` | The correction of the small latent for Qwen-Image 2.1 |
