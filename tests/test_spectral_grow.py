"""CPU tests: real comfy KSAMPLER and flow model sampling, an oracle denoiser in place of the network.

run: <ComfyUI python> tests/test_spectral_grow.py     (set COMFY_ROOT when the pack is not inside ComfyUI/custom_nodes)
"""
import math
import os
import sys
import types
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
COMFY = os.environ.get("COMFY_ROOT", os.path.normpath(os.path.join(HERE, "..", "..", "..")))
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.dirname(HERE))
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import torch  # noqa: E402
import comfy.conds  # noqa: E402
import comfy.latent_formats  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_sampling  # noqa: E402
import comfy.patcher_extension as pe  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.utils  # noqa: E402
sys.argv = sys.argv[:1]
torch.set_num_threads(8)

from spectral_grow import grow, layout, spectral, trace  # noqa: E402

SIGMAS = torch.tensor([1.0, 0.97222, 0.9375, 0.89286, 0.83333, 0.75, 0.625, 0.41667, 0.0])


class Sampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
    pass


def randn(*shape, seed=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


class Oracle:
    """Stands in for the CFGGuider: its denoised answer is the target image at the size it is asked for."""

    def __init__(self, target, cond=None, control=None):
        self.target, self.seen, self.cfg = target, [], 1.0
        entry = {"model_conds": cond or {}}
        if control is not None:
            entry["control"] = control
        self.conds = {"positive": [entry]}
        sampling = Sampling()
        self.inner_model = types.SimpleNamespace(
            model_sampling=sampling, latent_format=comfy.latent_formats.Flux2(),
            scale_latent_inpaint=lambda sigma, noise, latent_image, **kw: sampling.noise_scaling(sigma, noise, latent_image))
        self.model_patcher = types.SimpleNamespace(model=self.inner_model, get_model_object=lambda name: sampling)

    def __call__(self, x, sigma, model_options={}, seed=None):
        self.seen.append((x.clone(), float(sigma[0])))
        return spectral.resize(self.target, x.shape[-2:], pack=2)


class Real(Oracle):
    """The path of CFGGuider.predict_noise, real: sampling_function, calc_cond_batch and its wrappers. Only the network is
    faked (``comfy.samplers._calc_cond_batch``, see ``fake_network``); the conditional answer is the target, the negative
    one is 0.8 of it. ``calls`` lists what the network was asked: (rows of latent, sigma, number of conds, negative given)."""

    def __init__(self, target, cfg=2.5, fail_at=None):
        super().__init__(target)
        self.cfg, self.calls, self.options, self.fail_at = cfg, [], [], fail_at
        self.conds["negative"] = [{"model_conds": {}}]

    def __call__(self, x, sigma, model_options={}, seed=None):
        self.seen.append((x.clone(), float(sigma[0])))
        self.options.append(model_options)
        return comfy.samplers.sampling_function(self.inner_model, x, sigma, self.conds["negative"], self.conds["positive"],
                                                self.cfg, model_options=model_options, seed=seed)

    def network(self, model, conds, x_in, timestep, model_options):
        self.calls.append((x_in.shape[-2], float(timestep.max()), len(conds), conds[1] is not None))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise RuntimeError("the network failed")
        cond = spectral.resize(self.target, x_in.shape[-2:], pack=2)
        return [torch.zeros_like(x_in) if c is None else cond * (0.8 if i else 1.0) for i, c in enumerate(conds)]

    def negatives(self, rows):
        """The negative prompt computations at ``rows`` rows of latent."""
        return sum(1 for r, _, _, neg in self.calls if r == rows and neg)


def fake_network(test, guider):
    patcher = unittest.mock.patch.object(comfy.samplers, "_calc_cond_batch", guider.network)
    patcher.start()
    test.addCleanup(patcher.stop)


def load_pack(name):
    """The pack's __init__ as ComfyUI loads it, under a module name of its own."""
    import importlib.util
    root = os.path.dirname(HERE)
    spec = importlib.util.spec_from_file_location(name, os.path.join(root, "__init__.py"), submodule_search_locations=[root])
    pack = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    return pack


class FlowPatcher(comfy.model_patcher.ModelPatcher):
    """A ModelPatcher for nodes that read the model sampling of the model they patch."""

    def get_model_object(self, name):
        return Sampling()


def patcher_cls(cls=comfy.model_patcher.ModelPatcher):
    cpu = torch.device("cpu")
    return cls(torch.nn.Linear(1, 1), cpu, cpu)


def run(wrapper, oracle, noise, sigmas=SIGMAS, latent=None, mask=None, callback=None, sampler="euler", stages=None,
        model_options=None, seed=5, seeds=None):
    ks = comfy.samplers.ksampler(sampler)
    if stages is not None or seeds is not None:  # the sigmas and the seed every stage was really given
        inner = ks.sampler_function

        def spy(model, x, sig, *a, **kw):
            if stages is not None:
                stages.append(sig.tolist())
            if seeds is not None:
                seeds.append(kw["extra_args"].get("seed"))
            return inner(model, x, sig, *a, **kw)
        ks.sampler_function = spy
    wrappers = [wrapper] if wrapper else []
    ex = pe.WrapperExecutor.new_class_executor(ks.sample, ks, wrappers)
    latent = torch.zeros_like(noise) if latent is None else latent
    options = {} if model_options is None else model_options
    return ex.execute(oracle, sigmas, {"model_options": options, "seed": seed}, callback, noise, latent, mask, True)


class SpectralMath(unittest.TestCase):
    def test_unpack_inverts_pack(self):
        z = randn(1, 128, 6, 4)
        self.assertEqual(tuple(spectral.unpack(z, 2).shape), (1, 32, 12, 8))
        self.assertTrue(torch.equal(spectral.repack(spectral.unpack(z, 2), 2), z))

    def test_unpack_matches_the_vae_order(self):
        from einops import rearrange
        z = randn(1, 128, 6, 4)
        self.assertTrue(torch.equal(spectral.unpack(z, 2), rearrange(z, "b (c p q) i j -> b c (i p) (j q)", p=2, q=2)))

    def test_low_band_of_white_noise_is_white(self):
        low = spectral.low_band(randn(1, 128, 64, 64), (32, 32), pack=2)
        self.assertEqual(tuple(low.shape), (1, 128, 32, 32))
        self.assertAlmostEqual(float(low.std()), 1.0, delta=0.02)

    def test_resize_keeps_a_flat_latent_flat(self):
        out = spectral.resize(torch.full((1, 128, 8, 12), 0.7), (4, 6), pack=2)
        self.assertTrue(torch.allclose(out, torch.full((1, 128, 4, 6), 0.7), atol=1e-5))

    def test_aligned_sigma_matches_equation_s1(self):
        self.assertAlmostEqual(spectral.aligned_sigma(0.75, 2.0), 2 * 0.75 / 1.75, places=7)

    def test_expand_turns_a_small_flow_state_into_a_large_one(self):
        # x0 has no frequency above the small grid, so the expanded state must be exactly (1-s)x0 + s*noise
        small = randn(1, 128, 8, 8, seed=1)
        x0 = spectral.resize(small, (16, 16), pack=2)
        noise = randn(1, 128, 16, 16, seed=2)
        s = 0.75
        state = (1 - s) * small + s * spectral.low_band(noise, (8, 8), pack=2)
        big, s2 = spectral.expand(state, s, noise, pack=2)
        self.assertTrue(torch.allclose(big, (1 - s2) * x0 + s2 * noise, atol=1e-4))


class Plan(unittest.TestCase):
    def test_grows_at_the_first_sigma_at_or_below_the_threshold(self):
        self.assertEqual(grow.switch_index(SIGMAS, 0.8), 5)
        self.assertEqual(grow.switch_index(SIGMAS, 0.75), 5)

    def test_no_switch_when_only_the_final_zero_is_below(self):
        self.assertIsNone(grow.switch_index(SIGMAS, 0.2))

    def test_small_size_keeps_whole_tokens_and_non_square_shape(self):
        self.assertEqual(layout.Image(torch.zeros(1, 1, 96, 64), 2).small_size(0.5), (48, 32))
        self.assertEqual(layout.Image(torch.zeros(1, 1, 93, 63), 2).small_size(0.5), (46, 32))


class Wrapper(unittest.TestCase):
    def setUp(self):
        self.target = randn(1, 128, 16, 12, seed=3)
        self.noise = randn(1, 128, 16, 12, seed=4)

    def test_early_steps_run_small_and_late_steps_run_full_size(self):
        o = Oracle(self.target)
        out = run(grow.make_wrapper(0.5, 0.8), o, self.noise)
        self.assertEqual([tuple(x.shape[-2:]) for x, _ in o.seen], [(8, 6)] * 5 + [(16, 12)] * 3)
        self.assertTrue(torch.allclose(out, self.target, atol=1e-4))

    def test_large_stage_starts_from_the_aligned_state(self):
        o = Oracle(self.target)
        run(grow.make_wrapper(0.5, 0.8), o, self.noise)
        x, s = o.seen[5]
        s2 = spectral.aligned_sigma(0.75, 2.0)
        low = spectral.resize(spectral.resize(self.target, (8, 6), pack=2), (16, 12), pack=2)
        self.assertAlmostEqual(s, s2, places=5)
        self.assertTrue(torch.allclose(x, (1 - s2) * low + s2 * self.noise, atol=1e-3))

    def test_progress_counts_every_step_once(self):
        seen = []
        run(grow.make_wrapper(0.5, 0.8), Oracle(self.target), self.noise,
            callback=lambda i, x0, x, total: seen.append((i, total)))
        self.assertEqual(seen, [(i, 8) for i in range(8)])

    def test_multistep_sampler_works(self):
        out = run(grow.make_wrapper(0.5, 0.8), Oracle(self.target), self.noise, sampler="res_multistep")
        self.assertTrue(torch.allclose(out, self.target, atol=1e-3))

    def assert_untouched(self, **kw):
        oracle_kw = {k: kw.pop(k) for k in ("cond", "control") if k in kw}
        threshold = kw.pop("threshold", 0.8)
        a, b = Oracle(self.target, **oracle_kw), Oracle(self.target, **oracle_kw)
        with self.assertLogs("SpectralGrow", "WARNING"):
            out = run(grow.make_wrapper(0.5, threshold), a, self.noise, **kw)
        self.assertTrue(torch.equal(out, run(None, b, self.noise, **kw)))
        self.assertEqual({tuple(x.shape[-2:]) for x, _ in a.seen}, {(16, 12)})

    def test_partial_denoise_falls_back_to_the_stock_run(self):
        self.assert_untouched(sigmas=SIGMAS[4:], latent=self.target)

    def test_inpaint_mask_falls_back_to_the_stock_run(self):
        self.assert_untouched(mask=torch.ones(1, 1, 16, 12))

    def test_size_bound_conditioning_falls_back_to_the_stock_run(self):
        self.assert_untouched(cond={"c_concat": object()})

    def test_controlnet_falls_back_to_the_stock_run(self):
        self.assert_untouched(control=object())

    def test_unreachable_threshold_falls_back_to_the_stock_run(self):
        self.assert_untouched(threshold=0.1)


class Turbo(unittest.TestCase):
    def setUp(self):
        self.target, self.noise = randn(1, 128, 16, 12, seed=3), randn(1, 128, 16, 12, seed=4)

    def calls(self, sampler="euler", **kw):
        o = Oracle(self.target)
        out = run(grow.make_wrapper(0.5, 0.8, **kw), o, self.noise, sampler=sampler)
        self.assertTrue(torch.allclose(out, self.target, atol=2e-3))
        return [s for x, s in o.seen if x.shape[-2] == 8], [s for x, s in o.seen if x.shape[-2] == 16]

    def test_a_two_call_sampler_finishes_its_step_before_the_latent_grows(self):
        for name in ("heun", "exp_heun_2_x0", "exp_heun_2_x0_sde"):
            with self.subTest(name):
                small, large = self.calls(name)
                self.assertEqual((len(small), len(large)), (10, 5))

    def test_early_substeps_split_only_the_steps_on_the_small_latent(self):
        small, large = self.calls(early_substeps=2)
        plain_small, plain_large = self.calls()
        self.assertEqual(len(small), 2 * len(plain_small))
        self.assertEqual(large, plain_large)
        for s in plain_small:
            self.assertTrue(any(abs(s - t) < 1e-6 for t in small))

    def test_shifted_tail_moves_every_remaining_step_by_the_same_ratio(self):
        _, large = self.calls(tail="shifted")
        want = [spectral.aligned_sigma(s, 2.0) for s in (0.75, 0.625, 0.41667)]
        for a, b in zip(large, want):
            self.assertAlmostEqual(a, b, places=4)

    def test_renoise_puts_the_full_size_state_back_to_a_higher_sigma(self):
        # plain: the latent grows at sigma 0.75, which becomes 0.857 at full size
        o = Oracle(self.target)
        out = run(grow.make_wrapper(0.5, 0.8, renoise=0.95), o, self.noise)
        large = [(x, s) for x, s in o.seen if x.shape[-2] == 16]
        _, plain = self.calls()
        self.assertAlmostEqual(large[0][1], 0.95, places=4)
        self.assertEqual([round(s, 4) for _, s in large[1:]], [round(s, 4) for s in plain])
        left = (large[0][0] - 0.05 * self.target) / 0.95  # what is left without the picture is unit white noise
        self.assertAlmostEqual(float(left.std()), 1.0, delta=0.03)
        power = trace.ring_power(left, 1.0, 2)
        power = power[power > 0]  # a latent this small leaves some rings empty
        self.assertLess(float((power - 1).abs().max()), 0.35)
        self.assertTrue(torch.allclose(out, self.target, atol=2e-3))

    def test_renoise_below_the_sigma_of_the_growth_changes_nothing(self):
        a = run(grow.make_wrapper(0.5, 0.8), Oracle(self.target), self.noise)
        o = Oracle(self.target)
        b = run(grow.make_wrapper(0.5, 0.8, renoise=0.5), o, self.noise)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(len([1 for x, _ in o.seen if x.shape[-2] == 16]), len(self.calls()[1]))

    # eight steps of the "normal" scheduler on MOSS-Image: the last one starts at sigma 0.0244
    NORMAL = torch.tensor([1.0, 0.9679, 0.9264, 0.8706, 0.7914, 0.6705, 0.4631, 0.0244, 0.0])

    def test_a_last_step_the_sampler_has_already_looked_at_costs_no_call(self):
        # two-call samplers end a step with a call at the next sigma; "euler" does not and keeps its last call
        for name, calls in (("exp_heun_2_x0_sde", 14), ("exp_heun_2_x0", 14), ("heun", 14), ("euler", 8)):
            for mode in ("fixed", "auto"):
                with self.subTest(name, mode=mode):
                    o, seen = Oracle(self.target), []
                    out = run(grow.make_wrapper(0.5, 0.8, mode=mode), o, self.noise, sigmas=self.NORMAL, sampler=name,
                              callback=lambda i, x0, x, total: seen.append((i, total)))
                    self.assertEqual(len(o.seen), calls)
                    self.assertEqual([i for i, _ in seen], list(range(8)))
                    self.assertTrue(torch.allclose(out, self.target, atol=1e-5))

    def test_a_last_step_with_real_noise_left_keeps_its_call(self):
        o = Oracle(self.target)
        run(grow.make_wrapper(0.5, 0.8), o, self.noise, sampler="exp_heun_2_x0_sde")  # the last step starts at 0.417
        self.assertEqual(len(o.seen), 15)

    def test_progress_ends_at_the_last_step_with_substeps(self):
        seen = []
        run(grow.make_wrapper(0.5, 0.8, early_substeps=2), Oracle(self.target), self.noise,
            callback=lambda i, x0, x, total: seen.append((i, total)))
        self.assertEqual([i for i, _ in seen], list(range(13)))  # 5 steps in halves, then 3
        self.assertEqual(seen[-1], (12, 13))


def field(size, level, seed):
    """A packed latent with power ~ 1/f^2 times exp(level * f): ``level`` sets how much fine detail it has."""
    h, w = size[0] * 2, size[1] * 2
    f = torch.sqrt(torch.fft.fftfreq(h)[:, None] ** 2 + torch.fft.fftfreq(w)[None] ** 2) / 0.5
    amp = 0.5 / f.clamp(min=1 / 64) * torch.exp(level * f / 2)
    z = torch.fft.ifft2(torch.fft.fft2(randn(1, 32, h, w, seed=seed), norm="ortho") * amp, norm="ortho").real
    return spectral.repack(z, 2)


SIDES = (0.5, 0.75)


def synthetic_stats(size=(64, 48)):
    """Calibration on twelve synthetic frames; the small latents are plain resizes (no VAE)."""
    full, sides = [], {s: [] for s in SIDES}
    for i in range(12):
        z = field(size, -1.5 + 0.25 * i, seed=100 + i)
        full.append(trace.ring_power(z, 1.0, 2).log())
        for s in SIDES:
            small = spectral.resize(z, (round(size[0] * s), round(size[1] * s)), 2)
            sides[s].append(trace.ring_power(small, s, 2).log())
    error = {s: torch.full((trace.RINGS + 1,), 0.01) for s in SIDES}
    return trace.Stats.fit(torch.stack(full), {s: torch.stack(v) for s, v in sides.items()}, error)


class Trace(unittest.TestCase):
    def test_white_noise_has_unit_ring_power_at_any_side(self):
        for side in (1.0, 0.5):
            p = trace.ring_power(randn(1, 128, 48, 32), side, 2)
            top = round(side * trace.RINGS)
            self.assertTrue(torch.allclose(p[2:top + 1], torch.ones(top - 1), atol=0.1))

    def test_a_vertical_stripe_pattern_does_not_count_as_detail(self):
        wave = torch.cos(2 * torch.pi * 0.375 * torch.arange(64)).expand(1, 32, 96, 64)
        z = randn(1, 128, 48, 32) + spectral.repack(wave.contiguous(), 2)
        self.assertAlmostEqual(float(trace.ring_power(z, 1.0, 2)[24]), 1.0, delta=0.1)

    def test_floor_inverts_the_transition_time(self):
        for power in (0.1, 0.5, 3.0):
            t = trace.transition_sigma(power, 0.04)
            self.assertAlmostEqual(trace.noise_floor(t, 0.04), power, places=5)

    def test_unseen_detail_is_inferred_from_the_small_noisy_latent(self):
        stats, size, t = synthetic_stats(), (64, 48), 0.8
        for level in (-1.4, 1.0):
            x0 = field(size, level, seed=7)
            small = spectral.resize(x0, (32, 24), 2)
            x = (1 - t) * small + t * randn(*small.shape, seed=8)
            got = stats.estimate(x, small, t, 0.5, 0.75, 2)
            truth = float(trace.ring_power(x0, 1.0, 2)[round(0.75 * trace.RINGS)].log())
            self.assertAlmostEqual(got, truth, delta=0.25)

    def test_stats_survive_json(self):
        import json
        a = synthetic_stats()
        b = trace.Stats.from_dict(json.loads(json.dumps(a.to_dict())))
        x = field((32, 24), 0.0, seed=9)
        self.assertAlmostEqual(a.estimate(x, x, 0.8, 0.5, 0.6, 2), b.estimate(x, x, 0.8, 0.5, 0.6, 2), places=4)

    def test_shipped_statistics_load(self):
        self.assertIsNotNone(trace.load_stats("flux2"))


class Auto(unittest.TestCase):
    def sizes(self, level, sampler="euler", sigmas=SIGMAS):
        o = Oracle(field((64, 48), level, seed=11))
        out = run(grow.make_wrapper(0.5, 0.8, "auto", 0.04, synthetic_stats()), o, randn(1, 128, 64, 48, seed=12),
                  sampler=sampler, sigmas=sigmas)
        self.assertEqual(tuple(out.shape), (1, 128, 64, 48))
        self.assertTrue(torch.allclose(out, o.target, atol=2e-3))
        return [x.shape[-2] for x, _ in o.seen]

    def test_latent_only_grows_and_ends_at_full_size(self):
        seen = self.sizes(0.0)
        self.assertEqual(seen, sorted(seen))
        self.assertEqual((seen[0], seen[-1], len(seen)), (32, 64, 8))

    def test_detailed_frame_grows_earlier_than_a_smooth_one(self):
        self.assertGreater(sum(self.sizes(1.2)), sum(self.sizes(-1.4)))

    def test_other_samplers_run_in_auto_mode(self):
        for name in ("res_multistep", "dpmpp_2m", "heun", "euler_ancestral", "er_sde", "exp_heun_2_x0_sde"):
            with self.subTest(name):
                self.assertEqual(self.sizes(0.0, sampler=name)[-1], 64)

    def test_progress_counts_every_step_once_in_auto_mode(self):
        seen = []
        run(grow.make_wrapper(0.5, 0.8, "auto", 0.04, synthetic_stats()), Oracle(field((64, 48), 0.0, seed=11)),
            randn(1, 128, 64, 48, seed=12), callback=lambda i, x0, x, total: seen.append((i, total)))
        self.assertEqual(seen, [(i, 8) for i in range(8)])


def flow_schedule(steps, shift):
    t = torch.linspace(1, 0, steps + 1, dtype=torch.float64)
    return (shift * t / (1 + (shift - 1) * t)).float()


def shifted_sampling(shift):
    sampling = Sampling()
    sampling.set_parameters(shift=shift)
    return sampling


def position(schedule, sigma):
    """Fractional index of ``sigma`` in ``schedule`` (written here on its own, not taken from grow)."""
    for k in range(len(schedule) - 1):
        if schedule[k] >= sigma >= schedule[k + 1]:
            return k + (schedule[k] - sigma) / (schedule[k] - schedule[k + 1])
    return float(len(schedule) - 1)


class Glide(unittest.TestCase):
    def setUp(self):
        self.sigmas = flow_schedule(25, 5.0)
        self.target, self.noise = randn(1, 128, 16, 12, seed=3), randn(1, 128, 16, 12, seed=4)

    def go(self, sigmas=None, sampler="euler", **kw):
        stages, o = [], Oracle(self.target)
        out = run(grow.make_wrapper(0.5, 0.8, **kw), o, self.noise, sigmas=self.sigmas if sigmas is None else sigmas,
                  sampler=sampler, stages=stages)
        return out, o, stages

    def lengths(self, stages):
        last = [float(s) for s in stages[-1]]
        places = [position(self.sigmas.tolist(), s) for s in last]
        return [b - a for a, b in zip(places[:-1], places[1:])]

    def test_glide_spreads_the_gap_over_the_next_steps(self):
        _, _, keep = self.go(tail="keep")
        _, _, glide = self.go(tail="glide")
        self.assertGreater(max(self.lengths(keep)), 4.0)
        self.assertLess(max(self.lengths(glide)), 1.8)

    def test_glide_changes_neither_the_cost_nor_the_end_of_the_schedule(self):
        _, ok, keep = self.go(tail="keep")
        out, og, glide = self.go(tail="glide")
        self.assertEqual(len(og.seen), len(ok.seen))
        self.assertEqual([len(s) for s in glide], [len(s) for s in keep])
        for s in glide:
            self.assertTrue(all(a > b for a, b in zip(s[:-1], s[1:])))
        self.assertEqual(glide[-1][-1], 0.0)
        self.assertLess(abs(glide[-1][-2] - keep[-1][-2]), 0.01)
        self.assertTrue(torch.allclose(out, self.target, atol=2e-3))

    def test_auto_keeps_a_short_schedule_and_glides_a_long_one(self):
        for steps in (8, 12):
            with self.subTest(steps=steps):
                sigmas = flow_schedule(steps, 3.0)
                a, oa, sa = self.go(sigmas, tail="auto")
                k, ok, sk = self.go(sigmas, tail="keep")
                self.assertEqual(sa, sk)
                self.assertTrue(torch.equal(a, k))
        self.assertEqual(self.go(tail="auto")[2], self.go(tail="glide")[2])
        self.assertNotEqual(self.go(tail="auto")[2], self.go(tail="keep")[2])

    def test_auto_is_the_default_of_the_wrapper(self):
        self.assertEqual(self.go()[2], self.go(tail="glide")[2])

    def test_several_growths_in_one_run(self):
        for name in ("euler", "exp_heun_2_x0_sde", "er_sde"):
            with self.subTest(name):
                stages, o = [], Oracle(field((64, 48), 1.2, seed=11))
                out = run(grow.make_wrapper(0.5, 0.8, "auto", 0.04, synthetic_stats()), o, randn(1, 128, 64, 48, seed=12),
                          sigmas=self.sigmas, sampler=name, stages=stages)
                self.assertGreaterEqual(len(stages), 3)
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(torch.allclose(out, o.target, atol=2e-2))
                for s in stages:
                    self.assertTrue(all(a > b for a, b in zip(s[:-1], s[1:])), s)
                self.assertEqual(stages[-1][-1], 0.0)

    def test_substeps_and_renoise_work_with_glide(self):
        for kw in ({"early_substeps": 2}, {"renoise": 0.9}):
            with self.subTest(**kw):
                out, o, stages = self.go(tail="glide", **kw)
                self.assertTrue(torch.allclose(out, self.target, atol=2e-3))
                self.assertLess(max(self.lengths(stages)), 2.0)
                self.assertEqual(stages[-1][-1], 0.0)

    def test_a_step_at_or_below_the_last_sigma_stays_where_the_scheduler_put_it(self):
        # normal, shift 5: ... 0.196, 0.0244, 0.0
        schedule = [float(s) for s in comfy.samplers.calculate_sigmas(shifted_sampling(5.0), "normal", 25)]
        self.assertAlmostEqual(schedule[-2], 0.0244, places=4)
        remaining = [s for s in schedule if s < schedule[10] - 1e-6]
        out = grow.glide(schedule, schedule[10], 0.93, remaining)
        self.assertEqual(out[-2:], remaining[-2:])
        self.assertGreater(out[0], remaining[0])  # the gap was there and the other steps did move
        self.assertTrue(all(a > b for a, b in zip(out[:-1], out[1:])))
        # exactly at the limit, and a step just above it, which does move
        for last, moves in ((grow.LAST_SIGMA, False), (grow.LAST_SIGMA + 0.01, True)):
            with self.subTest(last=last):
                tail = remaining[:-2] + [last, 0.0]
                out = grow.glide(schedule, schedule[10], 0.93, tail)
                self.assertEqual(out[-2] != last, moves)
                self.assertTrue(all(a > b for a, b in zip(out[:-1], out[1:])))

    def test_glide_does_not_cost_the_saved_last_call(self):
        sigmas = comfy.samplers.calculate_sigmas(shifted_sampling(5.0), "normal", 25)
        counts = {}
        for tail in ("keep", "glide"):
            stages, o = [], Oracle(field((64, 48), -1.4, seed=11))
            run(grow.make_wrapper(0.5, 0.8, "auto", 0.04, synthetic_stats(), tail=tail), o, randn(1, 128, 64, 48, seed=12),
                sigmas=sigmas, sampler="exp_heun_2_x0_sde", stages=stages)
            counts[tail] = len(o.seen)
            self.assertAlmostEqual(stages[-1][-2], 0.0244, places=4)
        self.assertEqual(counts["glide"], counts["keep"])

    def test_equal_neighbouring_sigmas_do_not_divide_by_zero(self):
        sigmas = self.sigmas.clone()
        sigmas[10:13] = sigmas[10]
        sigmas[18] = sigmas[19]
        out, _, stages = self.go(sigmas, tail="glide")
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(stages[-1][-1], 0.0)


class AutoRenoise(unittest.TestCase):
    """renoise < 0 means auto: 0.9 from GLIDE_STEPS steps on, off below."""

    def setUp(self):
        self.target, self.noise = randn(1, 128, 16, 12, seed=3), randn(1, 128, 16, 12, seed=4)

    def go(self, steps, wrapper=None, sampler="euler", **kw):
        stages, o = [], Oracle(self.target)
        wrapper = wrapper or grow.make_wrapper(0.5, 0.8, **kw)
        out = run(wrapper, o, self.noise, sigmas=flow_schedule(steps, 5.0), sampler=sampler, stages=stages)
        return out, stages

    def test_auto_value_is_the_constant(self):
        self.assertEqual(grow.AUTO_RENOISE, 0.9)

    def test_long_schedule_auto_equals_an_explicit_value_and_differs_from_off(self):
        for steps in (16, 25):
            with self.subTest(steps=steps):
                auto, stages = self.go(steps, renoise=-1.0)
                explicit, expected = self.go(steps, renoise=0.9)
                off, plain = self.go(steps, renoise=0.0)
                self.assertTrue(torch.equal(auto, explicit))
                self.assertEqual(stages, expected)
                self.assertNotEqual(stages, plain)  # the growth lands below 0.9, so the sigma 0.9 step is added
                self.assertEqual(len(stages[-1]), len(plain[-1]) + 1)
                self.assertFalse(torch.equal(auto, off))

    def test_short_schedule_auto_equals_off(self):
        for sampler in ("euler", "heun", "exp_heun_2_x0_sde"):
            with self.subTest(sampler=sampler):
                auto, stages = self.go(8, sampler=sampler, renoise=-1.0)
                off, plain = self.go(8, sampler=sampler, renoise=0.0)
                self.assertTrue(torch.equal(auto, off))
                self.assertEqual(stages, plain)

    def test_the_boundary_is_glide_steps(self):
        below, _ = self.go(grow.GLIDE_STEPS - 1, renoise=-1.0)
        below_off, _ = self.go(grow.GLIDE_STEPS - 1, renoise=0.0)
        at, _ = self.go(grow.GLIDE_STEPS, renoise=-1.0)
        at_on, _ = self.go(grow.GLIDE_STEPS, renoise=0.9)
        self.assertTrue(torch.equal(below, below_off))
        self.assertTrue(torch.equal(at, at_on))

    def test_the_same_wrapper_decides_again_on_every_run(self):
        wrapper = grow.make_wrapper(0.5, 0.8, renoise=-1.0)
        for steps, want in ((25, 0.9), (8, 0.0), (25, 0.9), (8, 0.0)):
            with self.subTest(steps=steps):
                got, _ = self.go(steps, wrapper=wrapper)
                expected, _ = self.go(steps, renoise=want)
                self.assertTrue(torch.equal(got, expected))

    def test_auto_works_with_cfg_until_and_early_substeps(self):
        for kw in ({"cfg_until": 0.6}, {"early_substeps": 2}, {"cfg_until": 0.6, "early_substeps": 2}):
            with self.subTest(**kw):
                out, stages = self.go(25, renoise=-1.0, **kw)
                self.assertTrue(torch.isfinite(out).all())
                self.assertEqual(stages[-1][-1], 0.0)
                explicit, _ = self.go(25, renoise=0.9, **kw)
                self.assertTrue(torch.equal(out, explicit))

    def test_glide_steps_is_sixteen_and_both_sides_of_the_boundary_are_pinned(self):
        self.assertEqual(grow.GLIDE_STEPS, 16)
        # literal step counts: 15 is a short schedule (keep, no renoise), 16 a long one (glide, renoise at 0.9)
        short, _ = self.go(15, renoise=-1.0)
        short_off, stages_short = self.go(15, renoise=0.0, tail="keep")
        long, stages_long = self.go(16, renoise=-1.0)
        long_on, expected = self.go(16, renoise=0.9, tail="glide")
        self.assertTrue(torch.equal(short, short_off))
        self.assertTrue(torch.equal(long, long_on))
        self.assertEqual(stages_long, expected)
        _, kept = self.go(16, renoise=-1.0, tail="keep")
        self.assertNotEqual(stages_long, kept)  # at 16 the tail glides
        _, kept_15 = self.go(15, renoise=0.0, tail="keep")
        self.assertEqual(self.go(15, renoise=0.0)[1], kept_15)  # at 15 it does not

    def test_several_growths_pin_the_sigmas_of_every_stage(self):
        stages, o = [], Oracle(field((64, 48), 1.2, seed=11))
        run(grow.make_wrapper(0.5, 0.8, "auto", 0.04, synthetic_stats(), renoise=-1.0), o, randn(1, 128, 64, 48, seed=12),
            sigmas=flow_schedule(25, 5.0), stages=stages)
        self.assertEqual([len(s) for s in stages], [26, 17, 16, 15, 13, 11])
        # the first sigma of a stage is where the growth landed; only the growth to full size goes back up to 0.9
        want = [1.0, 0.909, 0.902, 0.901, 0.881, 0.9]
        for stage, first in zip(stages, want):
            self.assertAlmostEqual(stage[0], first, delta=1.5e-3)
        sizes = [x.shape[-2] for x, _ in o.seen]
        self.assertEqual([sizes[i] for i in (0, 9, 10, 12, 13, 16)], [32, 36, 40, 48, 60, 64])
        # the last two stages in full: after a growth the steps glide the gap measured on the ORIGINAL schedule (never on the
        # already glided one), and the last stage starts with the renoise step 0.9 before the sigma of the growth
        for stage, want in ((stages[4], [0.881, 0.853, 0.822, 0.787, 0.747, 0.701, 0.647, 0.584, 0.51, 0.42, 0.311, 0.175, 0.0]),
                            (stages[5], [0.9, 0.798, 0.757, 0.71, 0.656, 0.591, 0.515, 0.424, 0.313, 0.176, 0.0])):
            self.assertEqual(len(stage), len(want))
            for got, expected in zip(stage, want):
                self.assertAlmostEqual(got, expected, delta=1.5e-3)
        original = flow_schedule(25, 5.0).tolist()
        for stage in stages[1:]:
            places = [position(original, s) for s in stage[1:] if s > 0]
            self.assertLess(max(b - a for a, b in zip(places[:-1], places[1:])), 1.8)

    def renoised_state(self, seed):
        o = Oracle(self.target)
        run(grow.make_wrapper(0.5, 0.8, renoise=0.9), o, self.noise, sigmas=flow_schedule(25, 5.0), seed=seed)
        return [x for x, s in o.seen if abs(s - 0.9) < 1e-4 and x.shape[-2] == 16][0]

    def test_the_renoise_noise_follows_the_seed_of_the_run(self):
        a, again, b = self.renoised_state(5), self.renoised_state(5), self.renoised_state(6)
        self.assertTrue(torch.equal(a, again))
        self.assertFalse(torch.equal(a, b))
        # not only a different draw: what is left without the picture is white noise in both
        for state in (a, b):
            self.assertAlmostEqual(float(((state - 0.1 * self.target) / 0.9).std()), 1.0, delta=0.05)

    def test_every_stage_gets_its_own_seed(self):
        seeds, stages = [], []
        run(grow.make_wrapper(0.5, 0.8, "auto", 0.04, synthetic_stats(), renoise=-1.0), Oracle(field((64, 48), 1.2, seed=11)),
            randn(1, 128, 64, 48, seed=12), sigmas=flow_schedule(25, 5.0), stages=stages, seeds=seeds)
        self.assertGreaterEqual(len(stages), 3)
        self.assertEqual(seeds, [5 + k for k in range(len(stages))])

    def test_the_largest_seed_of_the_widget_runs_with_renoise(self):
        for seed in (2 ** 64 - 1, 2 ** 64 - 0x5EED, 2 ** 64 - 0x5EED - 1):
            with self.subTest(seed=seed):
                o = Oracle(self.target)
                out = run(grow.make_wrapper(0.5, 0.8, renoise=-1.0), o, self.noise, sigmas=flow_schedule(25, 5.0), seed=seed)
                self.assertTrue(torch.allclose(out, self.target, atol=2e-3))
                self.assertTrue(any(abs(s - 0.9) < 1e-4 for _, s in o.seen))  # the renoise step did run

    def test_the_node_defaults_to_auto(self):
        import importlib.util
        root = os.path.dirname(HERE)
        spec = importlib.util.spec_from_file_location("sg_pack3", os.path.join(root, "__init__.py"),
                                                      submodule_search_locations=[root])
        pack = sys.modules["sg_pack3"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack)
        node = pack.NODE_CLASS_MAPPINGS["SpectralGrow"]()
        field_ = node.INPUT_TYPES()["required"]["renoise"]
        self.assertEqual((field_[0], field_[1]["default"], field_[1]["min"], field_[1]["max"], field_[1]["step"]),
                         ("FLOAT", -1.0, -1.0, 0.98, 0.01))
        cpu = torch.device("cpu")
        model = comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), cpu, cpu)
        kind = pe.WrappersMP.SAMPLER_SAMPLE
        default = node.patch(model, 0.5, 0.8, True, "fixed")[0].get_all_wrappers(kind)[0]
        saved = node.patch(model, 0.5, 0.8, True, "fixed", renoise=0.0)[0].get_all_wrappers(kind)[0]
        got, _ = self.go(25, wrapper=default)
        expected, _ = self.go(25, renoise=0.9, cfg_until=0.6)
        off, _ = self.go(25, wrapper=saved)
        self.assertTrue(torch.equal(got, expected))
        self.assertFalse(torch.equal(got, off))  # a saved workflow holds renoise 0.0 and stays off


CALC = pe.WrappersMP.CALC_COND_BATCH


class NegativePrompt(unittest.TestCase):
    """cfg_until: no negative prompt at full size below that sigma. Full-size calls of SIGMAS are at 0.857, 0.625, 0.417."""

    def setUp(self):
        self.target, self.noise = randn(1, 128, 16, 12, seed=3), randn(1, 128, 16, 12, seed=4)

    def go(self, cfg_until=None, cfg=2.5, sampler="euler", sigmas=SIGMAS, model_options=None, fail_at=None, **kw):
        g = Real(self.target, cfg, fail_at)
        fake_network(self, g)
        kwargs = {} if cfg_until is None else {"cfg_until": cfg_until}
        with self.assertLogs("SpectralGrow", "INFO") as logs:
            out = run(grow.make_wrapper(0.5, 0.8, **kwargs, **kw), g, self.noise, sigmas=sigmas, sampler=sampler,
                      model_options=model_options)
        return out, g, logs.output[-1]

    def test_the_negative_is_not_computed_below_cfg_until_at_full_size(self):
        for until, skipped in ((0.6, 1), (0.7, 2), (0.3, 0), (0.0, 0)):
            with self.subTest(cfg_until=until):
                _, g, last = self.go(until)
                self.assertEqual(len(g.calls), 8)  # a skipped negative is not a skipped call
                self.assertEqual((g.negatives(8), g.negatives(16)), (5, 3 - skipped))
                self.assertEqual(("negative prompt skipped in %d calls" % skipped in last), skipped > 0)

    def test_only_the_calls_below_the_sigma_lose_their_negative(self):
        _, g, _ = self.go(0.7)
        full = [(round(s, 3), neg) for r, s, _, neg in g.calls if r == 16]
        self.assertEqual([neg for _, neg in full], [True, False, False])
        self.assertTrue(all(s >= 0.7 for s, neg in full if neg))

    def test_nothing_changes_at_cfg_1(self):
        for until in (0.6, 0.0):
            with self.subTest(cfg_until=until):
                _, g, last = self.go(until, cfg=1.0)
                self.assertEqual((len(g.calls), g.negatives(8), g.negatives(16)), (8, 0, 0))
                self.assertTrue(all(c[2] == 2 for c in g.calls))
                self.assertNotIn("skipped", last)

    def test_zero_is_the_code_as_it_was(self):
        mo = {}
        out, g, _ = self.go(0.0, model_options=mo)
        self.assertTrue(all(o is mo for o in g.options))
        self.assertEqual(mo, {})
        self.assertEqual(g.negatives(16), 3)
        default, _, _ = self.go()  # the default of make_wrapper is the old behaviour
        self.assertTrue(torch.equal(out, default))
        # a wrapper that is there and never fires changes nothing either
        idle, g2, _ = self.go(0.05)
        self.assertTrue(torch.equal(out, idle))
        self.assertEqual(g2.negatives(16), 3)

    def test_small_stages_never_see_the_wrapper(self):
        mo = {}
        _, g, _ = self.go(0.6, model_options=mo)
        self.assertEqual([o is mo for o in g.options], [True] * 5 + [False] * 3)
        for o, (x, _) in zip(g.options, g.seen):
            self.assertEqual(len(pe.get_all_wrappers(CALC, o, is_model_options=True)), 0 if x.shape[-2] == 8 else 1)

    def options(self):
        calls = []

        def user(executor, model, conds, x_in, timestep, model_options):
            calls.append(len(conds))
            return executor(model, conds, x_in, timestep, model_options)
        mo = {"transformer_options": {"wrappers": {CALC: {"user": [user]}}, "patches": {"a": [1, 2]}},
              "sampler_post_cfg_function": [lambda args: args["denoised"]]}
        return mo, comfy.model_patcher.create_model_options_clone(mo), calls

    def assert_same_options(self, mo, before):
        self.assertEqual(mo, before)  # same keys and values at every depth, the lists too
        self.assertEqual(list(mo["transformer_options"]["wrappers"]), [CALC])
        self.assertEqual(list(mo["transformer_options"]["wrappers"][CALC]), ["user"])
        self.assertEqual(len(mo["transformer_options"]["wrappers"][CALC]["user"]), 1)
        self.assertEqual(list(mo), ["transformer_options", "sampler_post_cfg_function"])
        self.assertEqual(list(mo["transformer_options"]), ["wrappers", "patches"])

    def test_the_callers_model_options_are_not_changed_and_their_wrappers_still_run(self):
        mo, before, calls = self.options()
        _, g, _ = self.go(0.6, model_options=mo)
        self.assertEqual(g.negatives(16), 2)
        self.assertEqual(len(calls), 8)  # the caller's own wrapper saw every call, small and full
        self.assert_same_options(mo, before)

    def test_the_callers_model_options_are_not_changed_when_the_run_fails(self):
        mo, before, calls = self.options()
        g = Real(self.target, fail_at=7)  # the second call at full size
        fake_network(self, g)
        with self.assertRaises(RuntimeError):
            run(grow.make_wrapper(0.5, 0.8, cfg_until=0.6), g, self.noise, model_options=mo)
        self.assertEqual(len(g.calls), 7)
        self.assert_same_options(mo, before)

    def test_a_second_run_of_the_same_options_starts_clean(self):
        mo = {}
        for _ in range(2):
            _, g, last = self.go(0.6, model_options=mo)
            self.assertIn("negative prompt skipped in 1 calls", last)
        self.assertEqual(mo, {})

    def test_stock_fallback_computes_every_negative(self):
        g = Real(self.target)
        fake_network(self, g)
        mo = {}
        with self.assertLogs("SpectralGrow", "WARNING"):
            run(grow.make_wrapper(0.5, 0.8, cfg_until=0.6), g, self.noise, sigmas=SIGMAS[4:], latent=self.target,
                model_options=mo)
        self.assertEqual((len(g.calls), g.negatives(16)), (4, 4))
        self.assertTrue(all(o is mo for o in g.options))
        self.assertEqual(mo, {})

    def test_a_sampler_that_ends_through_done_works(self):
        for name in ("exp_heun_2_x0_sde", "exp_heun_2_x0", "heun", "er_sde"):
            with self.subTest(name):
                seen = []
                g = Real(self.target)
                fake_network(self, g)
                with self.assertLogs("SpectralGrow", "INFO") as logs:
                    out = run(grow.make_wrapper(0.5, 0.8, cfg_until=0.6), g, self.noise, sigmas=Turbo.NORMAL, sampler=name,
                              callback=lambda i, x0, x, total: seen.append((i, total)))
                self.assertTrue(torch.isfinite(out).all())
                self.assertEqual([i for i, _ in seen], list(range(8)))
                below = [neg for r, s, _, neg in g.calls if r == 16 and s < 0.6 - 1e-6]
                self.assertTrue(below and not any(below))
                self.assertTrue(all(neg for r, s, _, neg in g.calls if r == 16 and s >= 0.6))
                self.assertIn("negative prompt skipped in %d calls" % len(below), logs.output[-1])

    def test_other_cond_layouts_pass_through(self):
        skipped = [0]
        wrapper = grow.negative_skipper(0.6, skipped)
        x, low = torch.zeros(1, 4, 2, 2), torch.tensor([0.1])
        seen = []

        def executor(model, conds, x_in, timestep, model_options):
            seen.append(conds)
            return [torch.full_like(x_in, i) for i in range(len(conds))]
        for conds in (["c", "n", "p"], ["c"], ["c", None], [None, "n"]):
            with self.subTest(conds=conds):
                out = wrapper(executor, None, conds, x, low, {})
                self.assertIs(seen[-1], conds)
                self.assertEqual(len(out), len(conds))
        self.assertEqual(skipped, [0])
        out = wrapper(executor, None, ["c", "n"], x, low, {})
        self.assertEqual(seen[-1], ["c", None])
        self.assertTrue(out[0] is out[1] or torch.equal(out[0], out[1]))
        self.assertEqual(skipped, [1])
        wrapper(executor, None, ["c", "n"], x, torch.tensor([0.6]), {})  # at the sigma itself it is computed
        self.assertEqual((seen[-1], skipped), (["c", "n"], [1]))


    def same_as_without(self, **kw):
        """cfg_until 0.6 gives the very bits and the very network calls of cfg_until 0, and says it skipped nothing."""
        mo = kw.pop("options", dict)
        out, g, last = self.go(0.6, model_options=mo(), **kw)
        ref, gref, _ = self.go(0.0, model_options=mo(), **kw)
        self.assertTrue(torch.equal(out, ref))
        self.assertEqual(g.calls, gref.calls)
        self.assertNotIn("skipped", last)
        return g

    def test_a_call_without_a_cond_passes_through(self):
        # Skip Layer Guidance asks twice, [cond, None] and then [None, uncond]; the second one is not "a negative to skip"
        import comfy_extras.nodes_slg as slg
        patched = slg.SkipLayerGuidanceDiTSimple.execute(patcher_cls(FlowPatcher), 0.0, 1.0, "7", "7").result[0]
        g = self.same_as_without(options=lambda: dict(patched.model_options))
        self.assertEqual(len(g.calls), 16)  # two network calls on each of the eight steps

    def test_samplers_that_use_the_negative_answer_at_any_cfg_always_get_it(self):
        names = [n for n in comfy.samplers.KSAMPLER_NAMES if n.endswith("_cfg_pp")]
        self.assertEqual(len(names), 7)
        for name in names:
            for cfg in (1.0, 2.5):
                with self.subTest(name, cfg=cfg):
                    g = self.same_as_without(sampler=name, cfg=cfg)
                    full = sum(1 for call in g.calls if call[0] == 16)
                    self.assertGreater(full, 2)
                    self.assertEqual(g.negatives(16), full)  # asked for at every full-size call, at CFG 1 too

    def test_a_pre_cfg_function_gets_the_real_negative(self):
        import comfy_extras.nodes_apg as apg
        for momentum in (0.0, 0.75, -0.5):
            with self.subTest(momentum=momentum):
                def fresh():
                    return dict(apg.APG.execute(patcher_cls(), 1.0, 5.0, momentum).result[0].model_options)
                self.assertTrue(fresh()["sampler_pre_cfg_function"])
                g = self.same_as_without(options=fresh)
                self.assertEqual(g.negatives(16), 3)

    def test_options_that_need_the_negative_pass_through_and_empty_ones_do_not(self):
        x, low, conds = torch.zeros(1, 4, 2, 2), torch.tensor([0.1]), ["c", "n"]
        seen = []

        def executor(model, conds, x_in, timestep, model_options):
            seen.append(list(conds))
            return [torch.zeros_like(x_in) for _ in conds]
        for options, passes in (({"disable_cfg1_optimization": True}, True), ({"sampler_pre_cfg_function": [print]}, True),
                                ({"sampler_pre_cfg_function": []}, False), ({"disable_cfg1_optimization": False}, False),
                                ({}, False)):
            with self.subTest(options=options):
                skipped = [0]
                grow.negative_skipper(0.6, skipped)(executor, None, conds, x, low, options)
                self.assertEqual((seen[-1], skipped[0]), (["c", "n"], 0) if passes else (["c", None], 1))

    def test_the_tooltip_names_what_always_computes_the_negative(self):
        tip = load_pack("sg_pack_tip").NODE_CLASS_MAPPINGS["SpectralGrow"].INPUT_TYPES()["optional"]["cfg_until"][1]["tooltip"]
        for word in ("cfg_pp", "APG"):
            self.assertIn(word, tip)


class QwenOracle(Oracle):
    """An Oracle with the Qwen-Image 2.1 latent: 64 channels, no token patch folded into them."""

    def __init__(self, target):
        super().__init__(target)
        self.inner_model.latent_format = comfy.latent_formats.QwenImage21()
        self.options = []

    def __call__(self, x, sigma, model_options={}, seed=None):
        self.seen.append((x.clone(), float(sigma[0])))
        self.options.append(model_options)
        return spectral.resize(self.target, x.shape[-2:], pack=1)


class Latents(unittest.TestCase):
    """One node for both latent formats: each gets its own token patch and its own statistics."""

    def loaded(self, oracle, noise, **kw):
        names, real = [], trace.load_stats

        def spy(name):
            names.append(name)
            return real(name)
        with unittest.mock.patch.object(trace, "load_stats", spy):
            out = run(grow.make_wrapper(0.5, 0.8, "auto", 0.01), oracle, noise, **kw)
        return names, out

    def test_each_latent_format_loads_its_own_statistics(self):
        flux = Oracle(field((64, 48), 0.0, seed=11))
        names, out = self.loaded(flux, randn(1, 128, 64, 48, seed=12))
        self.assertEqual(names, ["flux2"])
        self.assertTrue(torch.allclose(out, flux.target, atol=2e-3))
        qwen = QwenOracle(spectral.unpack(field((32, 24), 0.0, seed=11), 2).repeat(1, 2, 1, 1))
        names, out = self.loaded(qwen, randn(1, 64, 64, 48, seed=12))
        self.assertEqual(names, [])  # Qwen needs a resize map, not statistics
        self.assertTrue(torch.allclose(out, qwen.target, atol=2e-3))
        self.assertEqual((qwen.seen[0][0].shape[-2], qwen.seen[-1][0].shape[-2]), (32, 64))

    def test_only_flux2_has_a_token_patch_in_its_channels(self):
        self.assertEqual(grow.latent_kind(comfy.latent_formats.Flux2()), (2, "flux2", None))
        self.assertEqual(grow.latent_kind(comfy.latent_formats.QwenImage21()), (1, None, "qwen21"))
        self.assertEqual(grow.latent_kind(comfy.latent_formats.Flux()), (1, None, None))

    def test_auto_mode_on_qwen_is_one_late_jump_from_half_size_with_renoise(self):
        # 8 steps: SIGMAS reaches 0.68 at 0.625, the seventh step. The scale and switch_sigma widgets are not used
        for scale, switch in ((0.5, 0.8), (0.75, 0.9)):
            o, stages = QwenOracle(randn(1, 64, 64, 48, seed=3)), []
            run(grow.make_wrapper(scale, switch, "auto", 0.01, renoise=-1.0), o, randn(1, 64, 64, 48, seed=4), stages=stages)
            self.assertEqual([x.shape[-2] for x, _ in o.seen], [32] * 6 + [64] * 3)
            self.assertAlmostEqual(stages[-1][0], 0.9, places=5)
        o, stages = Oracle(field((64, 48), 0.0, seed=11)), []
        run(grow.make_wrapper(0.5, 0.8, "auto", 0.01, renoise=-1.0), o, randn(1, 128, 64, 48, seed=12), stages=stages)
        self.assertEqual(len(o.seen), 8)  # Flux 2 on a short schedule: no renoise, as before

    def test_auto_mode_does_not_warn_on_qwen(self):
        with self.assertNoLogs("SpectralGrow", "WARNING"):
            run(grow.make_wrapper(0.5, 0.8, "auto", 0.01), QwenOracle(randn(1, 64, 64, 48, seed=3)), randn(1, 64, 64, 48, seed=4))

    def test_an_unknown_latent_format_still_uses_the_fixed_switch(self):
        o = QwenOracle(randn(1, 16, 16, 12, seed=3))
        o.inner_model.latent_format = comfy.latent_formats.Flux()
        with self.assertLogs("SpectralGrow", "WARNING") as logs:
            run(grow.make_wrapper(0.5, 0.8, "auto", 0.01), o, randn(1, 16, 16, 12, seed=4))
        self.assertIn("switch_sigma", logs.output[0])
        self.assertEqual([x.shape[-2] for x, _ in o.seen], [8] * 5 + [16] * 3)

    def test_odd_qwen_sizes_run(self):
        o = QwenOracle(randn(1, 64, 91, 63, seed=3))
        out = run(grow.make_wrapper(0.5, 0.8, "auto", 0.01), o, randn(1, 64, 91, 63, seed=4))
        self.assertTrue(torch.allclose(out, o.target, atol=2e-3))

    def test_the_fallback_prefix_cache_of_qwen_is_off_for_the_run_only(self):
        # ComfyUI's PoseBranchCache raises when one run brings a second latent or batch size
        for mode, cfg_until in (("fixed", 0.0), ("auto", 0.6)):
            with self.subTest(mode=mode):
                mine = {"transformer_options": {"qwen_image21_cache": {"device": "gpu", "dtype": "int8"}, "keep": 1}}
                o = QwenOracle(randn(1, 64, 64, 48, seed=3))
                run(grow.make_wrapper(0.5, 0.8, mode, 0.01, cfg_until=cfg_until), o, randn(1, 64, 64, 48, seed=4), model_options=mine)
                self.assertEqual({m["transformer_options"]["qwen_image21_cache"]["device"] for m in o.options}, {"off"})
                self.assertEqual({m["transformer_options"]["keep"] for m in o.options}, {1})
                self.assertEqual(mine, {"transformer_options": {"qwen_image21_cache": {"device": "gpu", "dtype": "int8"}, "keep": 1}})

    def first_full_state(self, weight, bias, mode="fixed", scale=0.5):
        """The network answers at half size with half of (the resized target minus one); returns what the full stage starts from."""
        o = QwenOracle(spectral.resize(randn(1, 64, 32, 24, seed=3), (64, 48), 1))
        answer = QwenOracle.__call__

        def distorted(self, x, sigma, **kw):
            z = answer(self, x, sigma, **kw)
            return z if x.shape[-2] == 64 else (z - 1.0) / 2
        noise = randn(1, 64, 64, 48, seed=4)
        with unittest.mock.patch.object(QwenOracle, "__call__", distorted), \
                unittest.mock.patch.object(grow, "load_map", lambda name: (weight, bias)):
            run(grow.make_wrapper(scale, 0.8, mode, 0.01), o, noise)
        x, sigma = next((x, s) for x, s in o.seen if x.shape[-2] == 64)
        return x, (1 - sigma) * o.target + sigma * noise, [x.shape[-2] for x, _ in o.seen]

    def test_the_resize_map_repairs_the_small_latent_before_it_grows(self):
        weight = torch.zeros(64, 64, 3, 3)
        weight[range(64), range(64), 1, 1] = 2.0
        for mode in ("fixed", "auto"):
            with self.subTest(mode=mode):
                got, want, sizes = self.first_full_state(weight, torch.ones(64), mode)
                self.assertTrue(torch.allclose(got, want, atol=1e-3))
                self.assertEqual(set(sizes), {32, 64})  # one jump: the map is fitted to the full size
        off = torch.zeros(64, 64, 3, 3)
        off[range(64), range(64), 1, 1] = 1.0
        got, want, _ = self.first_full_state(off, torch.zeros(64))
        self.assertFalse(torch.allclose(got, want, atol=1e-1))

    def test_the_map_is_used_only_at_the_side_it_was_fitted_for(self):
        with unittest.mock.patch.object(grow, "remap", side_effect=AssertionError("used")):
            run(grow.make_wrapper(0.75, 0.8), QwenOracle(randn(1, 64, 64, 48, seed=3)), randn(1, 64, 64, 48, seed=4))

    def test_only_qwen_has_a_map(self):
        self.assertIsNone(grow.load_map("flux2"))
        weight, bias = grow.load_map("qwen21")
        self.assertEqual((tuple(weight.shape), tuple(bias.shape)), ((64, 64, 3, 3), (64,)))

    def test_flux2_options_are_not_touched(self):
        g = Real(randn(1, 128, 16, 12, seed=3))
        fake_network(self, g)
        run(grow.make_wrapper(0.5, 0.8), g, randn(1, 128, 16, 12, seed=4), model_options={"transformer_options": {}})
        self.assertTrue(all("qwen_image21_cache" not in m.get("transformer_options", {}) for m in g.options))


class VideoOracle(Oracle):
    """An Oracle with the packed MiniMax H3 latent (video + audio in one flat tensor). Like the real model, it cuts the pack
    by the ``latent_shapes`` of its conditioning, so a stage whose shapes were not updated fails here."""

    def __init__(self, video, audio, payload=None):
        super().__init__(video)
        self.audio, self.shapes = audio, [tuple(video.shape), tuple(audio.shape)]
        self.inner_model.latent_format = comfy.latent_formats.MiniMaxH3AV()
        self.inner_model.latent_shapes = self.shapes
        self.conds["positive"][0]["model_conds"] = {
            "latent_shapes": comfy.conds.CONDConstant(self.shapes), "minimax_payload": comfy.conds.CONDConstant(payload or {})}
        self.sample_sigmas = []

    def __call__(self, x, sigma, model_options={}, seed=None):
        shapes = self.conds["positive"][0]["model_conds"]["latent_shapes"].cond
        assert [tuple(s) for s in shapes] == [tuple(s) for s in self.inner_model.latent_shapes]
        assert x.shape[-1] == sum(math.prod(s[1:]) for s in shapes)
        video, audio = comfy.utils.unpack_latents(x, shapes)
        self.seen.append((video.clone(), audio.clone(), float(sigma[0])))
        self.sample_sigmas.append(model_options.get("transformer_options", {}).get("sample_sigmas"))
        return comfy.utils.pack_latents([spectral.resize(self.target, video.shape[-2:], 1), self.audio])[0]


class Video(unittest.TestCase):
    """MiniMax H3 video: only the picture grows, the audio keeps its length and moves to the new sigma."""

    def setUp(self):
        self.target, self.audio = randn(1, 24, 7, 16, 12, seed=3), randn(1, 32, 2, 40, seed=6)
        self.video_noise, self.audio_noise = randn(1, 24, 7, 16, 12, seed=4), randn(1, 32, 2, 40, seed=7)
        self.noise = comfy.utils.pack_latents([self.video_noise, self.audio_noise])[0]
        self.whole = comfy.utils.pack_latents([self.target, self.audio])[0]

    def oracle(self, **kw):
        return VideoOracle(self.target, self.audio, **kw)

    def test_early_steps_run_on_a_smaller_picture_with_all_frames_and_all_audio(self):
        for sampler in ("euler", "res_multistep", "heun"):
            with self.subTest(sampler):
                o = self.oracle()
                out = run(grow.make_wrapper(0.5, 0.8), o, self.noise, sampler=sampler)
                sizes = [tuple(v.shape[2:]) for v, _, _ in o.seen]
                self.assertEqual((sizes[0], sizes[-1], set(sizes)), ((7, 8, 6), (7, 16, 12), {(7, 8, 6), (7, 16, 12)}))
                self.assertEqual({tuple(a.shape) for _, a, _ in o.seen}, {(1, 32, 2, 40)})
                self.assertTrue(torch.allclose(out, self.whole, atol=2e-3))

    def test_both_streams_are_true_flow_states_at_the_new_sigma(self):
        o = self.oracle()
        run(grow.make_wrapper(0.5, 0.8), o, self.noise)
        video, audio, s = next(c for c in o.seen if c[0].shape[-2] == 16)
        self.assertAlmostEqual(s, spectral.aligned_sigma(0.75, 2.0), places=5)
        low = spectral.resize(spectral.resize(self.target, (8, 6), 1), (16, 12), 1)
        self.assertTrue(torch.allclose(video, (1 - s) * low + s * self.video_noise, atol=1e-3))
        self.assertTrue(torch.allclose(audio, (1 - s) * self.audio + s * self.audio_noise, atol=1e-3))

    def test_the_small_picture_keeps_whole_two_by_two_patches(self):
        target, noise = randn(1, 24, 2, 26, 38, seed=3), randn(1, 24, 2, 26, 38, seed=4)
        o = VideoOracle(target, self.audio)
        run(grow.make_wrapper(0.5, 0.8), o, comfy.utils.pack_latents([noise, self.audio_noise])[0])
        self.assertTrue(all(n % 2 == 0 for v, _, _ in o.seen for n in v.shape[-2:]))
        self.assertLess(o.seen[0][0].shape[-2], 26)

    def test_the_guider_gets_its_shapes_back(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                o = self.oracle()
                conds = o.conds

                def callback(i, x0, x, total):
                    if fail:
                        raise RuntimeError("stopped by the user")
                try:
                    run(grow.make_wrapper(0.5, 0.8), o, self.noise, callback=callback)
                except RuntimeError:
                    self.assertTrue(fail)
                self.assertIs(o.conds, conds)
                self.assertEqual(o.inner_model.latent_shapes, o.shapes)
                self.assertEqual(o.conds["positive"][0]["model_conds"]["latent_shapes"].cond, o.shapes)

    def test_previews_always_have_the_full_size(self):
        seen = []
        run(grow.make_wrapper(0.5, 0.8), self.oracle(), self.noise,
            callback=lambda i, x0, x, total: seen.append((i, total, x0.shape, x.shape)))
        self.assertEqual(seen, [(i, 8, self.noise.shape, self.noise.shape) for i in range(8)])

    def test_each_stage_tells_the_model_its_own_schedule(self):
        # the distilled output heads of a PDD LoRA are picked by the sigma's place in this schedule
        o = self.oracle()
        run(grow.make_wrapper(0.5, 0.8), o, self.noise)
        for (_, _, sigma), schedule in zip(o.seen, o.sample_sigmas):
            self.assertLess(float((schedule - sigma).abs().min()), 1e-5)

    def test_renoise_and_glide_work_on_the_pack(self):
        o = self.oracle()
        out = run(grow.make_wrapper(0.5, 0.8, tail="glide", renoise=0.95), o, self.noise, sigmas=flow_schedule(20, 12.0))
        self.assertTrue(torch.allclose(out, self.whole, atol=2e-3))
        self.assertAlmostEqual(next(s for v, _, s in o.seen if v.shape[-2] == 16), 0.95, places=4)

    def assert_stock(self, o, **kw):
        with self.assertLogs("SpectralGrow", "WARNING") as logs:
            out = run(grow.make_wrapper(0.5, 0.8), o, self.noise, **kw)
        self.assertIn("stock run", logs.output[0])
        self.assertEqual({v.shape[-2] for v, _, _ in o.seen}, {16})
        self.assertTrue(torch.allclose(out, self.whole, atol=2e-3))

    def test_keyframes_and_context_windows_stay_a_stock_run(self):
        self.assert_stock(self.oracle(payload={"keyframes": [{"latent": self.target[:, :, :1]}]}))
        self.assert_stock(self.oracle(), model_options={"context_handler": object()})

    def test_references_do_not_stop_the_growth(self):
        o = self.oracle(payload={"refs": [{"kind": "image", "latent": self.target[:, :, :1]}]})
        run(grow.make_wrapper(0.5, 0.8), o, self.noise)
        self.assertEqual(o.seen[0][0].shape[-2], 8)

    def test_another_packed_model_stays_a_stock_run(self):
        o = self.oracle()
        o.inner_model.latent_format = comfy.latent_formats.LTXAV()
        self.assert_stock(o)


class Scale(unittest.TestCase):
    def test_auto_mode_raises_a_scale_below_the_calibrated_sides_and_says_so_once(self):
        target, noise = field((64, 48), 0.0, seed=11), randn(1, 128, 64, 48, seed=12)
        for scale, says in ((0.25, True), (0.5, False)):
            with self.subTest(scale=scale):
                with self.assertLogs("SpectralGrow", "INFO") as logs:
                    run(grow.make_wrapper(scale, 0.8, "auto", 0.04, synthetic_stats()), Oracle(target), noise)
                told = [m for m in logs.output if "never smaller" in m]
                self.assertEqual(len(told), 1 if says else 0)
                if says:
                    self.assertIn("0.50", told[0])


class Node(unittest.TestCase):
    def test_node_patches_a_clone_only(self):
        import importlib.util
        root = os.path.dirname(HERE)
        spec = importlib.util.spec_from_file_location("sg_pack", os.path.join(root, "__init__.py"),
                                                      submodule_search_locations=[root])
        pack = sys.modules["sg_pack"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack)
        node = pack.NODE_CLASS_MAPPINGS["SpectralGrow"]()
        import comfy.model_patcher
        cpu = torch.device("cpu")
        model = comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), cpu, cpu)
        kind = pe.WrappersMP.SAMPLER_SAMPLE
        out = node.patch(model, 0.5, 0.8, True)[0]
        self.assertEqual(len(out.get_all_wrappers(kind)), 1)
        self.assertEqual(len(model.get_all_wrappers(kind)), 0)
        self.assertEqual(len(node.patch(out, 0.5, 0.7, True)[0].get_all_wrappers(kind)), 1)
        self.assertIs(node.patch(model, 0.5, 0.8, False)[0], model)
        self.assertEqual(list(node.INPUT_TYPES()["required"]),
                         ["model", "scale", "switch_sigma", "enabled", "mode", "tolerance", "early_substeps", "tail", "renoise"])
        # a new input goes last and is optional: saved workflows store widget values by position, and a prompt saved before
        # it existed has no value for it
        self.assertEqual(list(node.INPUT_TYPES()["optional"]), ["cfg_until"])
        cfg_until = node.INPUT_TYPES()["optional"]["cfg_until"]
        self.assertEqual((cfg_until[0], cfg_until[1]["default"], cfg_until[1]["min"], cfg_until[1]["max"], cfg_until[1]["step"]),
                         ("FLOAT", 0.6, 0.0, 1.0, 0.05))
        self.assertEqual(node.INPUT_TYPES()["required"]["tail"][0], ["auto", "keep", "glide", "shifted"])
        self.assertEqual(node.INPUT_TYPES()["required"]["tail"][1]["default"], "auto")
        self.assertEqual(len(node.patch(model, 0.5, 0.8, True, "auto", 0.04)[0].get_all_wrappers(kind)), 1)

    def test_a_prompt_saved_before_cfg_until_passes_the_validation_of_comfyui(self):
        import asyncio
        import execution
        import nodes

        class Source:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {}}
            RETURN_TYPES, FUNCTION, CATEGORY = ("MODEL",), "f", "test"

        class Sink:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"model": ("MODEL",)}}
            RETURN_TYPES, FUNCTION, CATEGORY, OUTPUT_NODE = (), "f", "test", True

        node = load_pack("sg_pack_validate").NODE_CLASS_MAPPINGS["SpectralGrow"]
        inputs = dict(model=["1", 0], scale=0.5, switch_sigma=0.8, enabled=True, mode="auto", tolerance=0.01, early_substeps=1,
                      tail="keep", renoise=0.9)  # the eight widgets of the commit before cfg_until existed

        def validate(**extra):
            prompt = {"1": {"class_type": "Source", "inputs": {}},
                      "2": {"class_type": "SpectralGrowUnderTest", "inputs": dict(inputs, **extra)},
                      "3": {"class_type": "Sink", "inputs": {"model": ["2", 0]}}}
            classes = {"Source": Source, "Sink": Sink, "SpectralGrowUnderTest": node}
            with unittest.mock.patch.dict(nodes.NODE_CLASS_MAPPINGS, classes):
                good, error, _, failed = asyncio.run(execution.validate_prompt("test", prompt, None))
            return good, error and error["type"], {k: [e["details"] for e in v["errors"]] for k, v in failed.items()}
        self.assertEqual(validate(), (True, None, {}))
        self.assertEqual(validate(cfg_until=0.6), (True, None, {}))
        # the control: a required widget that is missing is still refused, so the check can fail
        del inputs["renoise"]
        with self.assertLogs(level="ERROR"):
            refused = validate()
        self.assertEqual(refused, (False, "prompt_outputs_failed_validation", {"2": ["renoise"]}))

    def test_cfg_until_reaches_the_wrapper_and_an_old_prompt_gets_the_default(self):
        import importlib.util
        root = os.path.dirname(HERE)
        spec = importlib.util.spec_from_file_location("sg_pack2", os.path.join(root, "__init__.py"),
                                                      submodule_search_locations=[root])
        pack = sys.modules["sg_pack2"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack)
        node = pack.NODE_CLASS_MAPPINGS["SpectralGrow"]()
        cpu = torch.device("cpu")
        model = comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), cpu, cpu)
        target, noise = randn(1, 128, 16, 12, seed=3), randn(1, 128, 16, 12, seed=4)
        for kw, negatives in (({}, 2), ({"cfg_until": 0.0}, 3), ({"cfg_until": 0.7}, 1)):
            with self.subTest(**kw):
                patched = node.patch(model, 0.5, 0.8, True, "fixed", **kw)[0]
                wrapper = patched.get_all_wrappers(pe.WrappersMP.SAMPLER_SAMPLE)[0]
                g = Real(target)
                with unittest.mock.patch.object(comfy.samplers, "_calc_cond_batch", g.network):
                    run(wrapper, g, noise)
                self.assertEqual(g.negatives(16), negatives)


if __name__ == "__main__":
    unittest.main()
