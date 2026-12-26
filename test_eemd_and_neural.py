"""Check EEMD and the neural networks.

    python -m unittest test_eemd_and_neural
"""
import unittest

import numpy as np
import torch

import eemd
import neural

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
        model = neural.load("simple")
        np.testing.assert_array_equal(neural.clean_up(np.zeros(SR), SR, model), np.zeros(SR))
        with self.assertRaises(ValueError):
            neural.clean_up(np.ones(100), 44100, model)


if __name__ == "__main__":
    unittest.main()
