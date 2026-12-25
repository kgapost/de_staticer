"""Check the test audio and the scores with outputs whose right answer we know.

    python -m unittest
"""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import make_test_audio as audio
from measure import find_delay, score
from wav import read_wav, write_wav

SR = audio.SR
CASES = {c["name"]: c for c in audio.build_cases()}
WITH_PROBLEM = [c for c in CASES.values() if c["problem"] != "clean"]


def run(case, output):
    return score(case["clean"], case["input"], output, case["zones"], SR)


def block_zones(x, zones):
    """The crude fix: delete the whole frequency area."""
    s, f = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / SR)
    for low, high in zones:
        s[(f >= low - 30) & (f <= high + 30)] = 0
    return np.fft.irfft(s, len(x))


class TestAudio(unittest.TestCase):
    def test_same_every_time_and_no_clipping(self):
        for again in audio.build_cases():
            np.testing.assert_array_equal(again["input"], CASES[again["name"]]["input"])
            self.assertLessEqual(np.max(np.abs(again["input"])), 0.9001)

    def test_tones_have_the_stated_frequency_and_level(self):
        for source in audio.SOURCES:
            case = CASES[f"{source}_tone"]
            added = case["input"] - case["clean"]
            size = np.abs(np.fft.rfft(added)) * 2 / len(added)
            rms = np.sqrt(np.mean(case["clean"] ** 2))
            for tone in audio.TONES:
                level = size[round(tone["freq"] * audio.SECONDS)] / np.sqrt(2) / rms
                self.assertAlmostEqual(20 * np.log10(level), tone["level_db"], delta=0.1)

    def test_resonances_have_the_stated_gain(self):
        impulse = np.zeros(SR)
        impulse[0] = 1
        size = np.abs(np.fft.rfft(audio.apply_resonances(impulse, audio.RESONANCES)))
        for r in audio.RESONANCES:
            self.assertAlmostEqual(20 * np.log10(size[round(r["freq"])]), r["gain_db"], delta=0.3)

    def test_held_note_really_sits_on_the_problems(self):
        clean = CASES["held_clean"]["clean"]
        size = np.abs(np.fft.rfft(clean * np.hanning(len(clean))))
        for freq in (audio.RESONANCES[1]["freq"], audio.TONES[1]["freq"]):
            i = round(freq * audio.SECONDS)
            between = round((freq + audio.HELD_F0 / 2) * audio.SECONDS)
            self.assertGreater(size[i - 3 : i + 4].max(), 30 * size[between - 3 : between + 4].max())


class TestScore(unittest.TestCase):
    def test_perfect_output(self):
        for case in CASES.values():
            s = run(case, case["clean"])
            self.assertIn(s["removed"], (None, 100.0), case["name"])
            self.assertIn(s["lost"], (None, -100.0), case["name"])
            self.assertIn(s["damage"], (None, -100.0), case["name"])
            self.assertEqual(s["delay_ms"], 0, case["name"])

    def test_doing_nothing_removes_nothing(self):
        for case in WITH_PROBLEM:
            s = run(case, case["input"])
            self.assertAlmostEqual(s["removed"], 0, places=6)
            self.assertEqual(s["delay_ms"], 0, case["name"])

    def test_deleting_the_area_is_punished(self):
        for name in ("riff_tone", "riff_resonance", "chords_both"):
            case = CASES[name]
            s = run(case, block_zones(case["input"], case["zones"]))
            self.assertGreater(s["removed"], 15, name)  # the problem is gone...
            self.assertGreater(s["lost"], -1, name)  # ...and so is the music

    def test_less_problem_gives_a_better_score(self):
        for case in WITH_PROBLEM:
            scores = [run(case, case["clean"] + part * (case["input"] - case["clean"]))["removed"]
                      for part in (1, 0.5, 0.1, 0.01)]
            self.assertEqual(scores, sorted(scores), case["name"])
            self.assertGreater(scores[2], 14, case["name"])

    def test_exact_opposite_eq_fixes_a_resonance_after_the_amp_only(self):
        for source in audio.SOURCES:
            after, before = CASES[f"{source}_resonance"], CASES[f"{source}_before_amp"]
            fixed = audio.apply_resonances(after["input"], audio.RESONANCES, invert=True)
            self.assertGreater(run(after, fixed)["removed"], 60, source)
            fixed = audio.apply_resonances(before["input"], audio.RESONANCES, invert=True)
            self.assertLess(run(before, fixed)["removed"], 10, source)

    def test_quieter_output_counts_as_damage(self):
        case = CASES["riff_clean"]
        self.assertAlmostEqual(run(case, case["clean"] / 2)["damage"], -6.02, delta=0.05)

    def check_delays(self, output_name):
        for case in CASES.values():
            both, output = (case["clean"], case["input"]), case[output_name]
            for delay in (0, 1, 2400, 9600):
                late = np.concatenate([np.zeros(delay), output])
                self.assertEqual(find_delay(both, late, SR), delay, case["name"])
            self.assertEqual(find_delay(both, output[500:], SR), -500, case["name"])

    def test_delay_is_found_when_nothing_was_removed(self):
        self.check_delays("input")

    def test_delay_is_found_when_all_was_removed(self):
        self.check_delays("clean")

    def test_delay_is_corrected(self):
        case = CASES["riff_tone"]
        late = run(case, np.concatenate([np.zeros(2400), case["clean"]]))
        self.assertEqual(late["delay_ms"], 50)
        self.assertGreater(late["removed"], 60)

    def test_silent_output_is_not_a_good_score(self):
        s = run(CASES["riff_tone"], np.zeros(audio.N))
        self.assertAlmostEqual(s["lost"], 0, places=6)
        self.assertAlmostEqual(s["damage"], 0, places=6)


class TestWav(unittest.TestCase):
    def test_reads_the_formats_a_daw_exports(self):
        x = CASES["riff_clean"]["clean"][:SR]
        whole = np.round(x * 2**23).astype("<i4")
        pcm24 = whole.view(np.uint8).reshape(-1, 4)[:, :3]
        stereo24 = np.repeat(pcm24, 2, axis=0).tobytes()
        fmt = struct.pack("<HHIIHH", 1, 2, SR, SR * 6, 6, 24)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.wav"
            write_wav(path, x, SR)
            np.testing.assert_allclose(read_wav(path)[0], x, atol=1e-7)
            path.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(stereo24)) + b"WAVEfmt "
                             + struct.pack("<I", 16) + fmt + b"data"
                             + struct.pack("<I", len(stereo24)) + stereo24)
            y, sr = read_wav(path)
            self.assertEqual(sr, SR)
            np.testing.assert_allclose(y, x, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
