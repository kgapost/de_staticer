"""Check the test audio and the scores with outputs whose right answer we know.

    python -m unittest test_measure
"""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import make_test_audio as audio
import train
from measure import find_delay, score
from wav import read_wav, write_wav

SR = audio.SR
CASES = {c["name"]: c for c in audio.build_cases()}
WITH_PROBLEM = [c for c in CASES.values() if c["problem"] != "clean"]
TONES = [(c, i) for c in CASES.values() for i in c["items"] if i["type"] == "tone"]


def delete_areas(x, items):
    """The crude fix: delete everything within 60 Hz of every problem."""
    s, f = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / SR)
    for i in items:
        for freq in i.get("freqs", [i.get("freq")]):
            s[np.abs(f - freq) < 60] = 0
    return np.fft.irfft(s, len(x))


def run(case, output):
    return score(case["clean"], case["input"], output, SR)


class TestAudio(unittest.TestCase):
    def test_same_every_time(self):
        clean, notes = audio.make_music(audio.FIRST_TEST_SEED, "riff")
        again, _ = audio.make_music(audio.FIRST_TEST_SEED, "riff")
        np.testing.assert_array_equal(clean, again)
        for problem in ("steady", "mixed"):
            np.testing.assert_array_equal(
                audio.make_problem(clean, notes, audio.FIRST_TEST_SEED, problem)[0],
                audio.make_problem(clean, notes, audio.FIRST_TEST_SEED, problem)[0])

    def test_no_clipping(self):
        for case in CASES.values():
            self.assertLessEqual(np.max(np.abs(case["input"])), 0.9001, case["name"])

    def test_there_are_several_tones_with_harmonics_of_both_kinds(self):
        self.assertEqual({i["follow"] for _, i in TONES}, {True, False})
        self.assertGreater(max(len(i["freqs"]) for _, i in TONES), 3)
        self.assertGreater(max(len(c["items"]) for c in CASES.values() if c["problem"] == "steady"), 1)

    def test_tones_are_quieter_than_the_music(self):
        for case in CASES.values():
            if case["problem"] in ("steady", "following"):
                added = np.sqrt(np.mean((case["input"] - case["clean"]) ** 2))
                music = np.sqrt(np.mean(case["clean"] ** 2))
                self.assertLess(20 * np.log10(added / music), -12, case["name"])

    def test_notes_sometimes_overlap_with_the_tones(self):
        for case, item in TONES:
            self.assertGreaterEqual(item["overlap"], 0.05, case["name"])
            self.assertLessEqual(item["overlap"], 0.8, case["name"])

    def test_tones_are_really_at_the_stated_frequencies(self):
        for case, item in TONES:
            if case["problem"] == "steady":
                added = case["input"] - case["clean"]
                size = np.abs(np.fft.rfft(added * np.hanning(len(added))))
                for f in item["freqs"]:
                    i = round(f * audio.SECONDS)
                    near = size[i - 40 : i + 41]
                    self.assertGreater(size[i - 1 : i + 2].max(), 100 * np.median(near), case["name"])

    def test_training_never_uses_the_test_music(self):
        used = [range(first, first + examples + train.CHECKS) for first, examples, _ in sorted(train.SETS.values())]
        for a, b in zip(used, used[1:]):  # and no two sets share music
            self.assertLessEqual(a.stop, b.start)
        self.assertLess(used[-1].stop, audio.FIRST_TEST_SEED)


class TestScore(unittest.TestCase):
    def test_perfect_output(self):
        for case in WITH_PROBLEM:
            s = run(case, case["clean"])
            self.assertEqual((s["removed"], s["lost"], s["delay_ms"]), (100, 0, 0), case["name"])
            self.assertAlmostEqual(s["error"], -100, delta=0.01)

    def test_doing_nothing(self):
        for case in CASES.values():
            s = run(case, case["input"])
            self.assertEqual(s["delay_ms"], 0, case["name"])
            if case["problem"] == "clean":
                self.assertIsNone(s["removed"])
                self.assertAlmostEqual(s["error"], -100, delta=0.01)
            else:
                self.assertAlmostEqual(s["removed"], 0, places=6)
                self.assertLess(s["lost"], 1.5, case["name"])

    def test_less_problem_gives_better_scores(self):
        for name in ("riff1_steady", "chords1_following", "lead1_resonance", "lead2_mixed"):
            case = CASES[name]
            s = [run(case, case["clean"] + part * (case["input"] - case["clean"]))
                 for part in (1, 0.5, 0.1, 0.01)]
            removed, error = [v["removed"] for v in s], [v["error"] for v in s]
            self.assertEqual(removed, sorted(removed), name)
            self.assertEqual(error, sorted(error, reverse=True), name)

    def test_cutting_everything_is_punished(self):
        for name in ("riff2_steady", "chords1_following", "lead1_mixed"):
            case = CASES[name]
            before, after = run(case, case["input"]), run(case, delete_areas(case["input"], case["items"]))
            self.assertGreater(after["removed"], 80, name)  # the problem is gone...
            self.assertGreater(after["lost"], before["lost"] + 5, name)  # ...and so is the music
            self.assertGreater(after["error"], before["error"], name)

    def test_silent_output_is_not_a_good_score(self):
        s = run(CASES["lead1_steady"], np.zeros(audio.SECONDS * SR))
        self.assertGreater(s["lost"], 20)
        self.assertAlmostEqual(s["error"], 0, places=6)

    def test_quieter_output_counts_as_error(self):
        case = CASES["riff1_clean"]
        self.assertAlmostEqual(run(case, case["clean"] / 2)["error"], -6.02, delta=0.05)

    def test_delay_is_found_and_corrected(self):
        for name in ("riff1_steady", "chords2_mixed", "lead1_resonance"):
            case = CASES[name]
            both = (case["clean"], case["input"])
            for output in both:
                for delay in (0, 1, 2048, 9600):
                    late = np.concatenate([np.zeros(delay), output])
                    self.assertEqual(find_delay(both, late, SR), delay, name)
                self.assertEqual(find_delay(both, output[500:], SR), -500, name)
        s = run(case, np.concatenate([np.zeros(2400), case["clean"]]))
        self.assertEqual(s["delay_ms"], 50)
        self.assertGreater(s["removed"], 99)


class TestWav(unittest.TestCase):
    def test_reads_the_formats_a_daw_exports(self):
        x = CASES["riff1_clean"]["clean"][:SR]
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
