import tempfile
import unittest
from pathlib import Path

import numpy as np

import make_test_audio as audio
import real_audio
import train
from wav import write_wav

SR = audio.SR


class TestRealAudio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean, notes = audio.make_music(80010, "riff", 21)
        cls.dirty, _ = audio.make_problem(cls.clean, notes, 80010, "mixed")

    def pair(self, clean, dirty, rate=SR):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / "clean.wav", Path(folder) / "dirty.wav"]
            for path, x in zip(paths, (clean, dirty)):
                write_wav(path, x, rate)
            return real_audio.read_pair(*paths)

    def test_a_good_pair_stays_as_it_is(self):
        [(dirty, clean)], remarks = self.pair(self.clean, self.dirty)
        np.testing.assert_allclose(clean, self.clean, atol=1e-6)
        np.testing.assert_allclose(dirty, self.dirty, atol=1e-6)
        self.assertFalse([r for r in remarks if "repaired" in r or "WARNING" in r])

    def test_delay_and_volume_are_repaired(self):
        late = np.concatenate([np.zeros(500), self.dirty])[: len(self.dirty)] * 0.5
        [(dirty, clean)], remarks = self.pair(self.clean, late)
        self.assertEqual(len([r for r in remarks if "repaired" in r]), 2, remarks)
        end = len(clean) - 1000
        error = np.sum((dirty - self.dirty[: len(dirty)])[:end] ** 2) / np.sum(self.dirty**2)
        self.assertLess(10 * np.log10(error), -35)

    def test_a_known_volume_difference_is_used(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / "clean.wav", Path(folder) / "dirty.wav"]
            for path, x in zip(paths, (self.clean, self.dirty * 10 ** (-0.71 / 20))):
                write_wav(path, x, SR)
            [(dirty, clean)], _ = real_audio.read_pair(*paths, -0.71)
        np.testing.assert_allclose(dirty, self.dirty, atol=1e-6)
        np.testing.assert_allclose(clean, self.clean, atol=1e-6)

    def test_wrong_files_are_refused(self):
        other, _ = audio.make_music(80011, "riff", 21)
        for clean, dirty in ((self.clean, other), (self.clean[: 10 * SR], self.dirty[: 10 * SR])):
            with self.assertRaises(ValueError):
                self.pair(clean, dirty)

    def test_stereo_gives_two_examples_only_if_the_sides_differ(self):
        both = np.stack([self.clean, self.clean], 1)
        self.assertEqual(len(self.pair(both, both)[0]), 1)
        both[:, 1] = np.roll(both[:, 1], 99) * 0.7
        self.assertEqual(len(self.pair(both, both)[0]), 2)

    def test_songs_are_split(self):
        parts = real_audio.split([f"song{i}" for i in range(20)])
        self.assertEqual([list(parts.values()).count(p) for p in ("train", "check", "test")], [14, 2, 4])
        self.assertEqual(real_audio.split(["a", "b", "c"], ["d"])["d"], "train")

    def test_pieces_for_training(self):
        rng = np.random.default_rng(0)
        song = np.stack([self.dirty, self.clean]).astype(np.float32)
        for _ in range(20):
            x, clean = train.song_piece([song], 12 * SR, rng)
            self.assertEqual((len(x), len(clean)), (12 * SR, 12 * SR))
            self.assertLessEqual(max(abs(x).max(), abs(clean).max()), 0.9001)


if __name__ == "__main__":
    unittest.main()
