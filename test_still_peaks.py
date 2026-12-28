"""Check the removal methods. The music here is neither in the test set nor used for training.

    python -m unittest test_still_peaks
"""
import unittest

import numpy as np

import make_test_audio as audio
from measure import score
from still_peaks import clean_up

SR = audio.SR
SEED = 80000


def case(style, problem, seed=SEED):
    clean, notes = audio.make_music(seed, style)
    return (clean, *audio.make_problem(clean, notes, seed, problem))


class TestStillPeaks(unittest.TestCase):
    def assert_tones_are_real(self, found, items):
        """Every tone that was found must be one that was really added."""
        real = [f for i in items if i["type"] == "tone" for f in i["freqs"]]
        for p in found:
            if p["type"] == "tone":
                self.assertLess(min(abs(p["freq"] - f) for f in real), 0.1, p)

    def test_clean_music_is_not_touched(self):
        for style in audio.STYLES:
            clean, x, _ = case(style, "clean")
            output, found = clean_up(x, SR)
            self.assertEqual(found, [], style)
            np.testing.assert_array_equal(output, x)

    def test_one_long_note_is_not_touched(self):
        for f0 in (102.8, 110.0, 132.8):
            rng = np.random.default_rng(1)
            t = np.arange(10 * SR) / SR
            x = sum(np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6)) * np.exp(-t * (1 + 0.15 * k) / 8) / k
                    for k in range(1, 40))
            x = np.tanh(3 * x) + 1e-4 * rng.standard_normal(len(t))
            self.assertEqual(clean_up(x, SR)[1], [], f0)

    def test_steady_tones_with_harmonics(self):
        for style in ("riff", "lead"):
            clean, x, items = case(style, "steady")
            output, found = clean_up(x, SR)
            self.assert_tones_are_real(found, items)
            before, after = score(clean, x, x, SR), score(clean, x, output, SR)
            self.assertGreater(after["removed"], 75, style)
            self.assertLess(after["lost"], 0.5, style)
            self.assertLess(after["error"], before["error"] - 10, style)

    def test_tones_that_follow_the_music(self):
        clean, x, items = case("lead", "following", SEED + 1)
        output, found = clean_up(x, SR)
        self.assert_tones_are_real(found, items)
        self.assertGreater(score(clean, x, output, SR)["removed"], 40)

    def test_resonance(self):
        clean, x, _ = case("chords", "resonance")
        output, _ = clean_up(x, SR)
        before, after = score(clean, x, x, SR), score(clean, x, output, SR)
        self.assertGreater(after["removed"], 75)
        self.assertLess(after["error"], before["error"] - 10)

    def test_static_that_stops_in_the_pauses(self):
        clean, x, items = case("riff", "steady")
        playing = np.arange(len(x)) // (2 * SR) % 2 == 0  # 2 s of music, 2 s of nothing
        output, found = clean_up(x * playing, SR)
        self.assert_tones_are_real(found, items)
        np.testing.assert_allclose(output[~playing], 0, atol=1e-12)
        before, after = (score(clean * playing, x * playing, v, SR) for v in (x * playing, output))
        self.assertGreater(after["removed"], 60)
        self.assertLess(after["error"], before["error"] - 5)

    def test_silence_and_short_audio_do_not_crash(self):
        noise = np.random.default_rng(0).standard_normal(SR)
        for x in (np.zeros(5 * SR), np.zeros(0), noise[:100], noise):
            output, found = clean_up(x, SR)
            self.assertEqual(found, [])
            np.testing.assert_array_equal(output, x)


if __name__ == "__main__":
    unittest.main()
