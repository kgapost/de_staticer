"""Check EEMD and the neural networks.

    python -m unittest test_eemd_and_neural
"""
import unittest

import numpy as np
import torch

import eemd
import hard_audio
import neural
import train
from hard_audio import make_static_example, make_hard_example

SR = 48000


class TestEemd(unittest.TestCase):
    def test_layers_add_up_to_the_input(self):
        x = np.random.default_rng(0).standard_normal(SR // 2)
        np.testing.assert_allclose(eemd.emd(x).sum(axis=0), x, atol=1e-9)
        np.testing.assert_allclose(eemd.eemd(x).sum(axis=0), x, atol=1e-9)

    def test_far_apart_tones_are_split(self):
        t = np.arange(SR) / SR
        high, low = np.sin(2 * np.pi * 3000 * t), np.sin(2 * np.pi * 300 * t)
        layers = eemd.emd(high + low)
        inside = slice(2000, -2000)
        self.assertGreater(np.corrcoef(layers[0][inside], high[inside])[0, 1], 0.99)
        self.assertGreater(np.corrcoef(layers[1][inside], low[inside])[0, 1], 0.99)

    def test_close_tones_stay_in_one_layer(self):
        """The known weakness: a resonance next to a note cannot be split off."""
        t = np.arange(SR) / SR
        both = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 1150 * t)
        layers = eemd.emd(both)
        self.assertGreater(np.corrcoef(layers[0], both)[0, 1], 0.95)

    def test_silence_and_short_audio_do_not_crash(self):
        for x in (np.zeros(SR), np.zeros(0), np.ones(100)):
            np.testing.assert_array_equal(eemd.clean_up(x, SR)[0], x)


class TestNeural(unittest.TestCase):
    def test_spectrum_and_back(self):
        x = torch.randn(2, 30001)
        torch.testing.assert_close(neural.to_audio(neural.to_spectrum(x), 30001), x,
                                   atol=1e-5, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a graphics card")
    def test_graphics_card_gives_the_same_average(self):
        for blocks in (1, 2, 281):
            level = torch.randn(2, blocks, 8)
            torch.testing.assert_close(neural.slow_average(level.cuda()).cpu(),
                                       neural.slow_average(level), atol=1e-4, rtol=0)

    def test_networks_only_use_the_past(self):
        for kind in neural.KINDS:
            model = neural.load(kind)
            x = neural.to_spectrum(0.1 * torch.randn(1, 2 * SR, generator=torch.Generator().manual_seed(0)))
            changed = x.clone()
            changed[:, 50:] = 0
            with torch.inference_mode():
                torch.testing.assert_close(model(x)[:, :50], model(changed)[:, :50],
                                           atol=1e-5, rtol=1e-4)

    def test_loudness_of_the_file_does_not_matter(self):
        x = np.random.default_rng(0).standard_normal(SR) * 0.1
        for kind in neural.KINDS:
            model = neural.load(kind)
            y = neural.clean_up(x, SR, model)
            self.assertEqual(len(y), len(x))
            np.testing.assert_allclose(neural.clean_up(x / 100, SR, model) * 100, y, atol=1e-3)

    def test_silence_and_wrong_sample_rate(self):
        model = neural.load("elaborate")
        np.testing.assert_array_equal(neural.clean_up(np.zeros(SR), SR, model), np.zeros(SR))
        with self.assertRaises(ValueError):
            neural.clean_up(np.ones(100), 44100, model)

    def test_pauses_are_not_learnt(self):
        """After a pause the networks must go on as if there had been none."""
        rng = torch.Generator().manual_seed(0)
        before, after = 0.1 * torch.randn(2, 1, 40, 1025, dtype=torch.complex64, generator=rng)
        noise = 1e-4 * torch.randn(1, 30, 1025, dtype=torch.complex64, generator=rng)
        for kind in neural.KINDS:
            model = neural.load(kind)
            with torch.inference_mode():
                together = model(torch.cat([before, after], 1))
                music = np.r_[np.ones(40, bool), np.zeros(30, bool), np.ones(40, bool)]
                for rule, silent in ((neural.HOLD, music & False), (neural.SKIP, ~music)):
                    rules = torch.tensor(neural.pause_rules(music, silent))
                    self.assertEqual(rules[60], rule)
                    y = model(torch.cat([before, noise, after], 1), None, rules)
                    torch.testing.assert_close(torch.cat([y[:, :40], y[:, 70:]], 1), together, atol=1e-5, rtol=1e-4)
                    self.assertEqual(torch.equal(y[:, 40:70], noise), rule == neural.SKIP)
                rules = torch.tensor([neural.LEARN] * 40 + [neural.RESTART] + [neural.LEARN] * 39)
                y = model(torch.cat([before, after], 1), None, rules)
                torch.testing.assert_close(y[:, 40:], model(after), atol=1e-5, rtol=1e-4)

                # At first it learns, as if the pause were music. Then it goes back.
                y = model(torch.cat([before, noise], 1), None, torch.tensor(neural.pause_rules(music, music & False))[:70])
                learnt = model(torch.cat([before, noise], 1))
                torch.testing.assert_close(y[:, :52], learnt[:, :52], atol=1e-5, rtol=1e-4)
                self.assertGreater((y[:, 60:] - learnt[:, 60:]).abs().max(), 1e-5)

    def test_what_counts_as_a_pause(self):
        self.assertEqual(neural.pause_rules([True] + [False] * 12 + [True], [False] * 14), [neural.LEARN] * 14)
        noise = torch.randn(1, 10 * neural.HOP, generator=torch.Generator().manual_seed(0)).repeat(1, 2)
        parts = [1e-3 * noise, 0.1 * noise, 1e-3 * noise, 0 * noise, 0.1 * noise]
        volume, rule = neural.follow_loudness(torch.cat(parts, 1))
        middle = rule[0, 15::20][:5].tolist()
        self.assertEqual(middle, [neural.LEARN, neural.LEARN, neural.HOLD, neural.SKIP, neural.LEARN])
        self.assertEqual((rule == neural.RESTART).sum(), 1)
        self.assertAlmostEqual(float(volume[0, 50]), 1, delta=0.1)
        _, rule = neural.follow_loudness(torch.cat(parts, 1), -60)
        self.assertEqual(rule[0, 55], neural.LEARN)

    def test_strength_scales_the_change_in_db(self):
        x = torch.randn(1, 20, 50, dtype=torch.complex64, generator=torch.Generator().manual_seed(0))
        y = 0.01 * x  # 40 dB quieter
        for strength, wanted in ((0, x), (0.5, 0.1 * x), (1, y)):
            torch.testing.assert_close(neural.weaken(x, y, strength), wanted, atol=1e-5, rtol=1e-3)

    def test_damage_ignores_static_that_is_left(self):
        rng = torch.Generator().manual_seed(0)
        clean, static, other = torch.randn(3, 1, 20, 50, dtype=torch.complex64, generator=rng)
        x = clean + static
        for left in (0, 0.4, 1):
            self.assertLess(train.damage(clean + left * static, clean, x).abs().max(), 1e-5)
        # Removing more than the static, or changing clean music, is damage.
        torch.testing.assert_close(train.damage(clean - 0.5 * static, clean, x), -0.5 * static)
        torch.testing.assert_close(train.damage(clean + other, clean, clean), other)

    def test_varied_music_and_pauses_for_training(self):
        for seed in range(80200, 80206):
            for make in (hard_audio.make_varied_example, hard_audio.make_pauses_example,
                         hard_audio.make_bass_example, hard_audio.make_crunch_example):
                x, clean = make(seed, 12)
                self.assertEqual((len(x), len(clean)), (12 * SR, 12 * SR))
                self.assertTrue(np.all(np.isfinite(x)) and np.all(np.isfinite(clean)))
                self.assertGreater(np.std(clean), 0)
        curve = hard_audio.play_and_pause(60 * SR, np.random.default_rng(0))
        self.assertTrue(0.3 < np.mean(curve > 0.99) < 0.95 and np.mean(curve == 0) > 0.05)

    def test_a_distorted_bass_has_more_highs(self):
        f = np.fft.rfftfreq(12 * SR, 1 / SR)
        for seed in (80210, 80211, 80212):
            highs = []
            for distorted in (False, True):
                power = abs(np.fft.rfft(hard_audio.make_bass(seed, 12, distorted)[0])) ** 2
                highs.append(power[f > 1000].sum() / power.sum())
                self.assertGreater(power[(f > 30) & (f < 400)].sum() / power.sum(), 0.1)
            self.assertGreater(highs[1], highs[0])

    def test_too_much_counts_only_large_changes_of_the_music(self):
        rng = torch.Generator().manual_seed(0)
        clean, static = torch.randn(2, 1, 20, neural.BINS, dtype=torch.complex64, generator=rng)
        x = clean + static
        for y in (clean, x, clean + 0.4 * static):  # static that is left does not count
            self.assertLess(train.too_much(y, clean, x).max(), 1e-3)
        for db, wanted in ((-0.5, 0), (0.5, 0), (-3, 2), (3, 2)):  # 1 dB is allowed here
            found = train.too_much(clean * 10 ** (db / 20), clean, clean, limit=1)
            torch.testing.assert_close(found, torch.full_like(found, wanted), atol=0.02, rtol=0)
        bands = train.third_octaves(neural.BINS, neural.SR / neural.WINDOW)
        self.assertEqual(bands[-1][1], neural.BINS)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(bands, bands[1:])))

    def test_a_bigger_network_starts_the_same(self):
        x = neural.to_spectrum(0.1 * torch.randn(1, SR, generator=torch.Generator().manual_seed(0)))
        small = neural.load("gentler")
        big = neural.grow(small, 32, 48)
        self.assertGreater(sum(p.numel() for p in big.parameters()), 1.9 * sum(p.numel() for p in small.parameters()))
        torch.testing.assert_close(big(x), small(x), atol=1e-5, rtol=1e-4)
        # The new parts must be able to learn.
        torch.mean(train.power(big(x) - 0.5 * x)).backward()
        self.assertGreater(big.out.weight.grad[:, 24:32].abs().max(), 0)

    def test_hard_examples(self):
        for seed, make in [(s, m) for s in range(6000, 6004) for m in (make_hard_example, make_static_example)]:
            x, clean = make(seed, 4)
            self.assertEqual((len(x), len(clean)), (4 * SR, 4 * SR))
            self.assertTrue(np.all(np.isfinite(x)) and np.any(clean))
            np.testing.assert_array_equal(make(seed, 4)[0], x)


if __name__ == "__main__":
    unittest.main()
