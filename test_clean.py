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
        with mock.patch("neural.clean_up", lambda x, *_: x):
            for seconds in (0, 0.01, 3, 7.4, 7.6, 10, 23.7):
                x = np.random.default_rng(0).standard_normal(int(seconds * SR))
                np.testing.assert_allclose(clean.run_network(x, None), x, atol=1e-12)

    def test_long_pauses(self):
        """Static that stops in a pause must still be removed right after it."""
        music, notes = audio.make_music(80002, "chords")
        x, _ = audio.make_problem(music, notes, 80002, "mixed")
        noise = 1e-3 * np.sqrt(np.mean(music**2)) * np.random.default_rng(0).standard_normal(4 * SR)

        def with_pauses(v, pause):
            return np.concatenate([np.concatenate([p, pause]) for p in v.reshape(5, 2 * SR)])

        for method in ("combined", "gentle", "gentler"):
            model = clean.load_model(method)
            usual = score(music, x, clean.clean_channel(x, SR, method, model), SR)
            for pause in (np.zeros(4 * SR), noise):
                y = clean.clean_channel(with_pauses(x, pause), SR, method, model)
                parts = y.reshape(5, 6 * SR)
                result = score(music, x, parts[:, : 2 * SR].ravel(), SR)
                self.assertGreater(result["removed"], usual["removed"] - 30, method)
                self.assertLess(result["error"], usual["error"] + 3, method)
                if not pause.any():
                    # Only the edges may change: the network works in blocks of 43 ms, and filters ring out.
                    np.testing.assert_allclose(parts[:, 2 * SR + SR // 5 : -2048], 0, atol=1e-6)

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
                if method not in ("equalizer", "saturator"):  # these remove nothing, on purpose
                    self.assertGreater(result["removed"], 40, method)
                self.assertEqual(result["delay_ms"], 0, method)
            self.assertEqual(source.read_bytes(), before)

            command = [sys.executable, clean.HERE / "clean.py", source, "-o", target, "-m", "still_peaks", "--mix"]
            mixed = {}
            for mix in ("0", "25", "100"):
                subprocess.run([*command, mix], check=True, capture_output=True)
                mixed[mix] = read_channels(target / "my song.wav")[0]
            np.testing.assert_allclose(mixed["0"], read_channels(source)[0], atol=1e-7)
            np.testing.assert_allclose(mixed["25"], 0.75 * mixed["0"] + 0.25 * mixed["100"], atol=1e-6)
            subprocess.run([*command, "25", "--listen-removed"], check=True, capture_output=True)
            removed = read_channels(target / "my song_removed.wav")[0]
            self.assertGreater(np.max(np.abs(removed)), 1e-4)
            np.testing.assert_allclose(removed + mixed["25"], mixed["0"], atol=1e-6)
            for name, wanted in (("0", mixed["0"]), ("99.999", mixed["100"])):
                subprocess.run([*command, "100", "--strength", name], check=True, capture_output=True)
                np.testing.assert_allclose(read_channels(target / "my song.wav")[0], wanted, atol=1e-4)
            self.assertNotEqual(subprocess.run([*command, "101"], capture_output=True).returncode, 0)
            self.assertNotEqual(subprocess.run([*command, "1", "--pause", "5"], capture_output=True).returncode, 0)
            subprocess.run([*command, "0", "--pause", "-40"], check=True, capture_output=True)

            # 96 kHz must give the same as 48 kHz.
            for new in (SR, 2 * SR):
                part = Path(folder) / f"{new}.wav"
                write_wav(part, clean.resample(x, rate, new)[: 10 * new], new)
                subprocess.run([sys.executable, clean.HERE / "clean.py", part, "-o", target, "-m", "gentle"],
                               check=True, capture_output=True)
            low, high = (read_channels(target / f"{new}.wav") for new in (SR, 2 * SR))
            self.assertEqual((high[1], len(high[0])), (2 * SR, 20 * SR))
            difference = clean.resample(high[0][:, 0], 2 * SR, SR)[: 10 * SR] - low[0][:, 0]
            self.assertLess(np.sum(difference**2), 1e-5 * np.sum(low[0] ** 2))
            (Path(folder) / f"{SR}.wav").unlink()
            (Path(folder) / f"{2 * SR}.wav").unlink()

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
