"""Check that plugin/Fill.cpp does the same as fill.py, and that the fill keeps its promises.

    python plugin/check_fill.py plugin/build/Release/try_fill.exe

1. C++ and Python give the same sound, with all kinds of settings.
2. The fill is never louder than the music around the holes, and only in the holes.
3. The same sound at 96 kHz.
4. How much of one processor core it needs for one channel, on average and at worst.
"""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import fill  # noqa: E402
from clean import resample  # noqa: E402

SR, DELAY = 48000, 3728


def music(seconds=6):
    """Notes with harmonics that change, and a frozen cut at 1000 and 2500 Hz."""
    rng = np.random.default_rng(1)
    t = np.arange(SR // 2) / SR
    notes = []
    for _ in range(2 * seconds):
        f = 110 * 2 ** (rng.integers(0, 24) / 12)
        parts = sum(np.sin(2 * np.pi * f * k * t + rng.uniform(0, 6)) / k for k in range(1, int(16000 / f)))
        notes.append(parts * np.exp(-t * 5) * np.minimum(1, t * 200))
    x = 0.1 * np.concatenate(notes)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    cut = sum(30 * np.exp(-0.5 * ((f - g) / 60) ** 2) for g in (1000, 2500))
    return x, np.fft.irfft(np.fft.rfft(x) * 10 ** (-cut / 20), len(x))


def run(program, before, after, s, rate=SR, piece=480):
    with tempfile.TemporaryDirectory() as folder:
        names = [str(Path(folder) / n) for n in ("before", "after", "out")]
        delay = DELAY * rate // SR
        for name, x in zip(names, (before, after)):
            np.pad(x, (0, delay)).astype("<f4").tofile(name)
        settings = [s.amount / 100, s.drive / 100, s.tone / 100, s.memory / 100, s.smooth / 100, s.width / 100,
                    s.quality, s.strength / 100, int(s.fixed), s.lows]
        done = subprocess.run([program, *names, str(rate), str(piece), *map(str, settings)], check=True, capture_output=True, text=True)
        return np.fromfile(names[2], "<f4").astype(float)[delay:], [float(v) for v in done.stdout.split()]


def level(x):
    return 10 * np.log10(np.mean(x**2) + 1e-20)


def main():
    program, good = sys.argv[1], []

    def check(name, value, ok):
        good.append(ok)
        print("ok  " if ok else "BAD ", f"{name}: {value}", flush=True)

    x, y = music()
    S = fill.Settings
    cases = {"normal": S(), "frozen": S(fixed=True), "wide, dark": S(width=60, tone=10, drive=90),
             "bright, no memory": S(tone=100, memory=0, drive=20, smooth=0), "all memory, 1x": S(memory=100, smooth=100, quality=1),
             "4x, half": S(quality=4, strength=50, amount=50), "little drive": S(drive=4),
             "more lows": S(lows=8, fixed=True), "less lows": S(lows=-8, fixed=True)}

    def both(s):
        return fill.fill(x, y, s), run(program, x, y, s)[0]

    start = SR  # the first second is still a bit different: Python knows what comes before the start
    with ThreadPoolExecutor(6) as pool:
        for name, (a, b) in zip(cases, pool.map(both, cases.values())):
            d = level((a - b)[start:]) - level(a[start:])
            check(f"1. {name}: difference between C++ and Python (dB)", f"{d:.0f}", d < -40)

    for name, s in (("normal", S()), ("frozen", S(fixed=True)), ("full drive", S(drive=100, smooth=0, fixed=True)),
                    ("more lows", S(lows=8, fixed=True))):
        details = {}
        out = fill.fill(x, y, s, details)
        inside = details["hole"][100:] > 1 - 10 ** (-0.5 / 20)  # at least 0.5 dB was removed
        p, around = (np.abs(details["out"]) ** 2)[100:], details["around"][100:]
        # the average level over the hole at 1000 Hz (frequencies 40 to 46) for every moment
        louder = 10 * np.log10(p[:, 40:46].mean(axis=1) / around[:, 40:46].mean(axis=1) + 1e-9)
        check(f"2. {name}: fill compared to the music around the hole, typical / highest (dB)",
              f"{np.median(louder):.1f} / {louder.max():.1f}", louder.max() <= 0)
        part = p[~inside].sum() / p.sum()
        check(f"2. {name}: part of the fill where nothing was removed (%)", f"{100 * part:.1f}", part < 0.1)
    same = fill.fill(x, x, S())
    check("2. No holes, no fill: largest sample", f"{np.abs(same).max():.1g}", np.abs(same).max() < 1e-9)

    normal = run(program, x, y, S())[0]
    double = run(program, resample(x, SR, 2 * SR), resample(y, SR, 2 * SR), S(), 2 * SR)[0]
    d = level((resample(double, 2 * SR, SR)[: len(x)] - normal)[start:-start]) - level(normal[start:-start])
    check("3. Difference at 96 kHz (dB)", f"{d:.0f}", d < -30)

    for rate, quality in ((SR, 1), (SR, 2), (SR, 4), (2 * SR, 4)):
        a, b = (np.tile(resample(v, SR, rate), 5) for v in (x, y))
        load = run(program, a, b, S(quality=quality), rate, 64 * rate // SR)[1]
        check(f"4. Load at {rate} Hz with {quality}x, average / slowest 1 of 1000 / worst of 1.3 ms pieces (%)",
              " / ".join(f"{v:.0f}" for v in load), load[0] < 15)
    if not all(good):
        sys.exit("Something is wrong.")


if __name__ == "__main__":
    main()
