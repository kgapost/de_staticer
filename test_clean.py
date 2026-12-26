"""Check the command line tool.

    python -m unittest test_clean
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import clean
import make_test_audio as audio
from measure import score
from wav import read_channels, read_wav, write_wav

SR = clean.SR


class TestClean(unittest.TestCase):
    def test_resample_keeps_the_sound(self):
        for rate in (22050, 44100, 88200, 96000):
            t = np.arange(rate) / rate
            wave = np.sin(2 * np.pi * 1000 * t) * np.hanning(rate)
            t = np.arange(SR) / SR
            right = np.sin(2 * np.pi * 1000 * t) * np.interp(t, np.arange(rate) / rate, np.hanning(rate))
            np.testing.assert_allclose(clean.resample(wave, rate, SR)[:SR], right, atol=1e-3)
            back = clean.resample(clean.resample(wave, rate, SR), SR, rate)[:rate]
            np.testing.assert_allclose(back, wave, atol=1e-6)

    def test_pieces_add_up(self):
        """With a network that changes nothing, cutting and joining must change nothing."""
        with mock.patch("neural.clean_up", lambda x, sr, model: x):
            for seconds in (0, 0.01, 3, 7.4, 7.6, 10, 23.7):
                x = np.random.default_rng(0).standard_normal(int(seconds * SR))
                np.testing.assert_allclose(clean.run_network(x, None), x, atol=1e-12)

    def test_stereo_at_44100_through_the_command_line(self):
        rate = 44100
        music, notes = audio.make_music(80001, "lead")
        x, _ = audio.make_problem(music, notes, 80001, "steady")
        music, x = (0.1 * clean.resample(v, SR, rate)[: 10 * rate] for v in (music, x))
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "my song.wav", Path(folder) / "out"
            write_wav(source, np.stack([x, 0.5 * x], axis=1), rate)
            before = source.read_bytes()
            for method in clean.METHODS:
                command = [sys.executable, clean.HERE / "clean.py", source, "-o", target, "-m", method]
                subprocess.run(command, check=True, capture_output=True)
                y, y_rate = read_channels(target / "my song.wav")
                self.assertEqual((y.shape, y_rate), ((len(x), 2), rate))
                np.testing.assert_allclose(y[:, 1], 0.5 * y[:, 0], atol=2e-4)
                result = score(music, x, y[:, 0], rate)
                self.assertGreater(result["removed"], 40, method)
                self.assertEqual(result["delay_ms"], 0, method)
            self.assertEqual(source.read_bytes(), before)

            write_wav(source, 0.1 * np.ones(100), rate)  # very short, and mono
            (Path(folder) / "broken.wav").write_bytes(b"no audio")
            done = subprocess.run([sys.executable, clean.HERE / "clean.py", folder, "-o", target],
                                  capture_output=True, text=True)
            self.assertIn("FAILED", done.stdout)
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual(len(read_wav(target / "my song.wav")[0]), 100)
            done = subprocess.run([sys.executable, clean.HERE / "clean.py", source, "-o", folder],
                                  capture_output=True, text=True)
            self.assertIn("different folder", done.stderr)


if __name__ == "__main__":
    unittest.main()
