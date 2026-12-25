"""Check the still-peak method on the test audio.

    python -m unittest test_still_peaks
"""
import unittest

import numpy as np

import make_test_audio as audio
from measure import score
from still_peaks import clean_up

SR = audio.SR
CASES = {c["name"]: c for c in audio.build_cases()}


def run(name):
    case = CASES[name]
    output, found = clean_up(case["input"], SR)
    before = score(case["clean"], case["input"], case["input"], case["zones"], SR)
    after = score(case["clean"], case["input"], output, case["zones"], SR)
    return output, found, before, after


class TestStillPeaks(unittest.TestCase):
    def assert_all_real(self, found, items):
        """Everything found must be a problem that was really added."""
        for p in found:
            limit = 0.05 if p["type"] == "tone" else 0.02 * p["freq"]
            self.assertTrue(any(p["type"] == q["type"] and abs(p["freq"] - q["freq"]) < limit
                                for q in items), p)

    def test_clean_music_is_not_touched(self):
        for source in audio.SOURCES:
            output, found, _, _ = run(f"{source}_clean")
            self.assertEqual(found, [], source)
            np.testing.assert_array_equal(output, CASES[f"{source}_clean"]["input"])

    def test_long_fading_note_without_a_pause_is_not_touched(self):
        for f0 in (102.8, 110.0, 132.8):
            rng = np.random.default_rng(1)
            dry = audio.place([(0.1, 11.89, 8.0, [f0])], rng)
            clean = audio.distort(dry / np.max(np.abs(dry)) + 1e-5 * rng.standard_normal(audio.N))
            self.assertEqual(clean_up(clean, SR)[1], [], f0)

    def test_added_tones_are_found_and_subtracted(self):
        for name in ("riff_tone", "chords_tone"):
            _, found, before, after = run(name)
            self.assert_all_real(found, audio.TONES)
            self.assertEqual(len(found), 3, name)
            self.assertGreater(after["removed"], 15, name)
            self.assertLess(after["lost"], before["lost"], name)
            self.assertLess(after["damage"], before["damage"], name)

    def test_resonances_in_chords_are_found_and_cut(self):
        _, found, before, after = run("chords_resonance")
        self.assert_all_real(found, audio.RESONANCES)
        self.assertEqual(len(found), 3)
        self.assertGreater(after["removed"], 15)
        self.assertLess(after["lost"], -15)
        self.assertLess(after["damage"], before["damage"])

    def test_both_problems_together(self):
        for name in ("riff_both", "chords_both"):
            _, found, before, after = run(name)
            self.assert_all_real(found, audio.RESONANCES + audio.TONES)
            self.assertGreater(after["removed"], 5, name)
            self.assertLess(after["damage"], before["damage"], name)

    def test_other_sample_rate(self):
        x = CASES["chords_resonance"]["input"]
        n = len(x) * 44100 // SR
        slower = np.fft.irfft(np.fft.rfft(x)[: n // 2 + 1], n) * n / len(x)
        self.assert_all_real(clean_up(slower, 44100)[1], audio.RESONANCES)

    def test_silence_and_short_audio_do_not_crash(self):
        noise = np.random.default_rng(0).standard_normal(SR)
        for x in (np.zeros(5 * SR), np.zeros(0), noise[:100], noise):
            output, found = clean_up(x, SR)
            self.assertEqual(found, [])
            np.testing.assert_array_equal(output, x)


if __name__ == "__main__":
    unittest.main()
