"""Check the settings that clean.py shares with the plugin, and the job runner for Reaper.

    python -m unittest test_settings
"""
import base64
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import clean
import fill
import plugin_settings
from wav import read_channels, write_wav

SR = clean.SR


def tone(freq, seconds=3.0, loud=0.1):
    return loud * np.sin(2 * np.pi * freq * np.arange(int(seconds * SR)) / SR)


def level(x):
    return 20 * np.log10(np.sqrt(np.mean(x[SR // 2 : -SR // 2] ** 2)) + 1e-12)


def curve_of(*holes):
    """A frozen reduction for the fill: how loud every frequency still is."""
    f = np.arange(fill.BINS) * SR / fill.WINDOW
    return np.prod([np.where(np.abs(f - g) < 150, 0.01, 1) for g in holes], axis=0)


def plugin_state(gains, freeze=True):
    """What getStateInformation() in plugin/Plugin.cpp writes, somewhere in the data of a DAW."""
    state = plugin_settings.FROZEN[:-1] + struct.pack("<?", freeze)
    for channel in gains:
        state += struct.pack("<?", True) + np.asarray(channel, "<f4").tobytes()
    for c in range(2):  # only the left channel has heard enough for the fill
        state += struct.pack("<?f", c == 0, 0.25) + np.concatenate([np.full(848, 3), np.full(848, -6), np.ones(848)]).astype("<f4").tobytes()
    return b"\x01\x00some header\x00\x01" + state + b"\x00the end"


class TestSettings(unittest.TestCase):
    def test_limits(self):
        x, y = tone(100) + tone(1000) + tone(10000), np.zeros(3 * SR)  # y: everything was removed
        np.testing.assert_array_equal(clean.soften(x, y, 1), y)
        result = clean.soften(x, y, 1, 400, 4000)
        self.assertLess(level(result - tone(100) - tone(10000)), -80)
        half = clean.soften(x, 0.1 * x, 0.5, 400, 4000)  # half of -20 dB, but only in the middle
        self.assertLess(level(half - tone(100) - tone(10000) - 10**-0.5 * tone(1000)), -80)

    def test_freeze_is_a_fixed_eq(self):
        x = tone(1000) + tone(3000)
        y = tone(1000) + 0.1 * tone(3000)
        curve = clean.typical_reduction(x, y)
        self.assertAlmostEqual(curve[128], 20, delta=1)  # 3000 Hz
        self.assertLess(curve[43], 0.5)  # 1000 Hz
        self.assertLess(level(clean.fixed_eq(x, curve, 1, 30, 20000) - y), -45)
        np.testing.assert_allclose(clean.fixed_eq(x, curve, 0, 30, 20000), x, atol=1e-9)

    def test_freeze_keeps_the_tone(self):
        """A tone that is only removed at times gets the fixed EQ that leaves it just as loud."""
        gone = np.repeat(np.tile([1.0, 0.1, 0.5], 10), SR // 5)
        x = tone(1000, 6) + tone(3000, 6)
        y = tone(1000, 6) + gone * tone(3000, 6)
        for emphasis in ((), [("bell", 6, 3000, 1)], [("bell", -10, 3000, 1)]):
            amount = clean.amounts(1, emphasis=emphasis)
            live = clean.soften(x, y, 1, emphasis=emphasis)
            still = clean.fixed_eq(x, clean.typical_reduction(x, y, amount=amount), 1, 30, 20000, emphasis)
            self.assertAlmostEqual(level(still - tone(1000, 6)), level(live - tone(1000, 6)), delta=0.2)

    def test_emphasis_makes_the_reduction_stronger_or_weaker(self):
        far = tone(100) + tone(1000) + tone(10000)
        y = 10**-0.5 * far  # everything is reduced by 10 dB
        bins = [round(f * 2048 / SR) for f in (100, 1000, 10000)]
        for band, expected in ((("low shelf", -16, 400, 0.7), (1.6, None, 10)), (("low shelf", 6.02, 400, 0.7), (20, None, 10)),
                               (("high shelf", -6.02, 3000, 0.7), (10, None, 5)), (("bell", 6.02, 1000, 1), (None, 20, None))):
            out = clean.soften(far, y, 1, emphasis=[band])
            amount = 10 * clean.amounts(1, emphasis=[band])[bins]
            for i, (f, wanted) in enumerate(zip((100, 1000, 10000), expected)):
                spectrum = [np.abs(np.fft.rfft(v[SR:-SR]))[f] for v in (far, out)]
                db = 20 * np.log10(spectrum[0] / spectrum[1])
                self.assertAlmostEqual(db, amount[i], delta=0.3)
                if wanted:
                    self.assertAlmostEqual(db, wanted, delta=0.4)

    def test_auto_gain(self):
        x = np.random.default_rng(0).standard_normal((3 * SR, 2)) * 0.1
        self.assertAlmostEqual(clean.makeup(x, 0.5 * x, SR), 2, places=3)
        self.assertEqual(clean.makeup(x, 0 * x, SR), 1)
        self.assertEqual(clean.makeup(x, 0.01 * x, SR), 4)  # not more than 12 dB

    def test_equalizer(self):
        x = tone(1000) + tone(3000)
        np.testing.assert_array_equal(clean.equalize(x, [("bell", 0, 1000, 1)]), x)
        bell, low, high = ("bell", 10, 3000, 8), ("low shelf", 10, 1700, 0.7), ("high shelf", 10, 1700, 0.7)
        louder = clean.equalize(x, [bell])
        self.assertLess(level(louder - tone(1000) - 10**0.5 * tone(3000)), -35)
        far = tone(50) + tone(15000)
        for band, expected in ((low, 10**0.5 * tone(50) + tone(15000)), (high, tone(50) + 10**0.5 * tone(15000))):
            self.assertLess(level(clean.equalize(far, [band]) - expected), -30)
            half = clean.equalize(tone(1700), [band])  # a shelf does half of its gain at its frequency
            self.assertAlmostEqual(level(half) - level(tone(1700)), 5, delta=0.05)
        for bands in ([bell], [low, bell, ("bell", -16, 400, 2), high], [("high shelf", -16, 8000, 2)]):
            y = clean.clean_channel(x, SR, "still_peaks", strength=0, emphasis=bands)
            self.assertLess(level(y - x), -120)
            np.testing.assert_allclose(clean.clean_channel(x, SR, "equalizer", emphasis=bands), clean.equalize(x, bands))
        dry = clean.clean_channel(x, SR, "saturator", filling=fill.Settings(drive=0))
        wet = clean.clean_channel(x, SR, "saturator", filling=fill.Settings(drive=100))
        np.testing.assert_array_equal(dry, x)
        self.assertGreater(level(wet - x), -40)
        self.assertAlmostEqual(level(wet), level(x), delta=1.5)

    def test_fill(self):
        t = np.arange(4 * SR) / SR
        loud = 0.02 + 0.2 * np.exp(-(t % 0.5) * 6)
        x = loud * sum(np.sin(2 * np.pi * 250 * k * t + k) / k for k in range(1, 60))
        f = np.fft.rfftfreq(len(x), 1 / SR)
        gap = np.abs(f - 1000) < 150
        y = np.fft.irfft(np.fft.rfft(x) * ~gap, len(x))  # the note has lost its harmonic at 1000 Hz
        self.assertLess(np.abs(fill.fill(x, x)).max(), 1e-9)  # no holes
        self.assertLess(np.abs(fill.fill(x, y, fill.Settings(amounts=0, drive=0))).max(), 1e-9)
        self.assertEqual(np.abs(fill.fill(x, y, fill.Settings(drive=0))).max(), 0)  # off
        out = fill.fill(x, y, fill.Settings(curve=curve_of(1000)))
        power = np.abs(np.fft.rfft(out)) ** 2
        self.assertGreater(power[gap].sum() / power.sum(), 0.97)  # only there
        self.assertGreater(power[np.abs(f - 1000) < 25].sum() / power.sum(), 0.8)  # and it is the harmonic
        self.assertLess(level(out), level(x - y))  # not louder than what is missing
        self.assertGreater(level(out), level(x - y) - 20)
        left, right, again = (fill.fill(x, y, fill.Settings(curve=curve_of(1000), movement=100, channel=c)) for c in (0, 1, 0))
        np.testing.assert_array_equal(left, again)  # it moves in the same way every time
        self.assertGreater(level(left - right), level(left) - 20)
        self.assertAlmostEqual(level(left), level(out), delta=1.5)
        more = fill.fill(x, y, fill.Settings(drive=200, curve=curve_of(1000)))
        self.assertGreater(level(more), level(out) + 20)  # loud enough to be heard over the music
        power = np.abs(np.fft.rfft(more)) ** 2
        self.assertGreater(power[gap].sum() / power.sum(), 0.97)
        for k in range(2, 7):  # loud at the start of every note, quiet at the end
            start = out[k * SR // 2 + 2000 : k * SR // 2 + 6000]
            end = out[(k + 1) * SR // 2 - 6000 : (k + 1) * SR // 2 - 2000]
            self.assertGreater(np.sum(start**2), 10 * np.sum(end**2))

    def test_attack(self):
        x = np.random.default_rng(0).standard_normal(2 * SR) * 0.1
        for start in (0.5, 1.0, 1.5):  # notes that fade away
            i = int(start * SR)
            x[i - SR // 2 : i] *= np.exp(-np.arange(SR // 2) / SR * 15)
        np.testing.assert_array_equal(clean.attack_gate(x[:, None], SR, 0), 1)
        gate = clean.attack_gate(np.stack([x, 0 * x], axis=1), SR, 20)
        for start in (0.5, 1.0):
            i = int(start * SR)
            np.testing.assert_array_equal(gate[i - SR // 10 : i], 1)  # earlier, the static would click
            np.testing.assert_array_equal(gate[i + SR // 250 : i + SR // 50], 0)
            np.testing.assert_array_equal(gate[i + SR // 20 : i + SR // 10], 1)
        self.assertTrue(np.all((gate >= 0) & (gate <= 1)))

    def test_frozen_reduction_of_the_plugin(self):
        gains = np.ones((2, 848))
        gains[0, 128], gains[1, 200] = 0.1, 0.5
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state"
            for data in (plugin_state(gains), base64.b64encode(plugin_state(gains))):
                path.write_bytes(data)
                (left, memory), (right, nothing) = plugin_settings.frozen_reduction(path)
                self.assertEqual((memory.loudness, memory.usual[5], memory.steady[5], nothing), (0.25, 3, -6, None))
                self.assertAlmostEqual(left[128], 20, places=4)
                self.assertAlmostEqual(right[200], 6.02, places=2)
                self.assertAlmostEqual(np.sum(left) + np.sum(right), 26.02, places=2)
            path.write_bytes(plugin_state(gains, freeze=False))
            with self.assertRaisesRegex(ValueError, "no frozen reduction"):
                plugin_settings.frozen_reduction(path)

    def test_job_of_reaper(self):
        """A good file, a missing file and a wrong setting. Names can have any characters."""
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / "Gitarre ü, 1.wav"
            write_wav(source, np.stack([tone(440, 1), tone(550, 1)], axis=1), SR)
            target, removed = folder / "new" / "ö.wav", folder / "new" / "ö removed.wav"
            options = ["--method", "still_peaks", "--mix", "50", "--auto-gain", "--pause=-40", "--low", "200", "--attack", "5",
                       "--emphasis-bell", "-6", "1800", "2", "--emphasis-bell", "3", "400", "1",
                       "--emphasis-low-shelf", "-2.5", "120", "0.7", "--emphasis-high-shelf", "0", "8000", "0.7",
                       "--fill-drive", "150", "--fill-amount", "80", "--fill-tone", "70", "--fill-lows", "-3", "--fill-movement", "120"]
            lines = [[source, target, removed, *options], [folder / "no.wav", folder / "a.wav", "", *options],
                     [source, folder / "b.wav", "", *options, "--high", "100"]]
            job = folder / "job.txt"
            job.write_text("\n".join("\t".join(map(str, line)) for line in lines) + "\n", encoding="utf-8")
            subprocess.run([sys.executable, clean.HERE / "reaper" / "run_job.py", job], check=True, capture_output=True)
            status = (folder / "job.txt.status").read_text(encoding="utf-8").splitlines()
            self.assertEqual(status[0], "ok")
            self.assertRegex(status[1], "^error FileNotFoundError")
            self.assertRegex(status[2], "^error .*--low and --high")
            total = read_channels(target)[0] + read_channels(removed)[0]
            np.testing.assert_allclose(total, read_channels(source)[0], atol=1e-6)
            self.assertEqual(sorted(p.name for p in folder.glob("**/*.wav")), sorted([source.name, target.name, removed.name]))


if __name__ == "__main__":
    unittest.main()
