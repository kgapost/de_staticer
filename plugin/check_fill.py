"""Check that plugin/Fill.cpp does the same as fill.py, and that the fill keeps its promises.

    python plugin/check_fill.py plugin/build/Release/try_fill.exe

1. C++ and Python give the same sound, with all kinds of settings, and also when the whole sound is saturated.
2. Up to 100 % drive the fill is never louder than the music around the holes. At 200 % it is. It is only in the holes.
3. The same sound at 96 kHz, and movement depends on the place in the song.
4. Movement: how much left and right differ, and the grain ends with the music.
5. How much of one processor core it needs for one channel, on average and at worst.
"""
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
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


f = np.arange(fill.BINS) * SR / fill.WINDOW
CURVE = 10 ** (-sum(30 * np.exp(-0.5 * ((f - g) / 60) ** 2) for g in (1000, 2500)) / 20)  # the same cut


def run(program, before, after, s, rate=SR, piece=480, time=0):
    with tempfile.TemporaryDirectory() as folder:
        names = [str(Path(folder) / n) for n in ("before", "after", "out")]
        extra = [np.broadcast_to(s.amounts, fill.BINS)]
        if s.curve is not None and not s.whole:
            memory = s.memory_of
            if memory is None:  # Python learns it from the whole sound
                fill.fill(before, after, replace(s, movement=0), details := {})
                memory = details["memory"]
            extra += [s.curve, [memory.loudness], memory.usual, memory.steady]
        np.concatenate(extra).astype("<f4").tofile(Path(folder) / "extra")
        delay = DELAY * rate // SR
        for name, x in zip(names, (before, after)):
            np.pad(x, (0, delay)).astype("<f4").tofile(name)
        settings = [s.amount / 100, s.drive / 100, s.tone / 100, s.memory / 100, s.smooth / 100, s.width / 100,
                    s.quality, Path(folder) / "extra", int(s.whole), s.lows, s.movement / 100, s.channel, time]
        done = subprocess.run([program, *names, str(rate), str(piece), *map(str, settings)], check=True, capture_output=True, text=True)
        return np.fromfile(names[2], "<f4").astype(float)[delay:], [float(v) for v in done.stdout.split()]


def both(program, x, y, s):
    return fill.fill(x, y, s), run(program, x, y, s)[0]


def move(x, y, movement):
    """How alike left and right are at 1000 and 2500 Hz, the level of the grain, and how much of it is left after the music."""
    quiet = np.where(np.arange(len(x)) % (2 * SR) < SR, 1, 0)  # every second one without music
    details = {}
    left, right = (fill.fill(x * quiet, y * quiet, fill.Settings(movement=movement, curve=CURVE, channel=c), details) for c in (0, 1))
    grain = details["grain"].reshape(-1, SR // 10)
    after = level(grain[[11, 31, 51]]) - level(grain[[2, 22, 42]])  # 100 to 200 ms after the music
    f, a, b = np.fft.rfftfreq(len(x), 1 / SR), np.fft.rfft(left), np.fft.rfft(right)
    same = [np.vdot(a[p], b[p]).real / np.sqrt(np.vdot(a[p], a[p]).real * np.vdot(b[p], b[p]).real) for p in (f < 1700, f > 1700)]
    return *same, level(details["grain"]) - level(details["still"]), after


def level(x):
    return 10 * np.log10(np.mean(x**2) + 1e-20)


def main():
    program, good = sys.argv[1], []

    def check(name, value, ok):
        good.append(ok)
        print("ok  " if ok else "BAD ", f"{name}: {value}", flush=True)

    x, y = music()
    S = fill.Settings
    cases = {"normal": S(), "frozen": S(curve=CURVE), "wide, dark": S(width=60, tone=10, drive=90),
             "bright, no memory": S(tone=100, memory=0, drive=20, smooth=0), "all memory, 1x": S(memory=100, smooth=100, quality=1),
             "4x, half": S(quality=4, amounts=0.5, amount=50), "little drive": S(drive=4),
             "more lows": S(lows=8, curve=CURVE), "less lows": S(lows=-8, curve=CURVE),
             "movement 60 %": S(movement=60), "movement 100 %, right": S(movement=100, channel=1, curve=CURVE),
             "movement 150 %, 1x": S(movement=150, quality=1), "movement 200 %, right": S(movement=200, channel=1, drive=150),
             "strong emphasis": S(amounts=np.linspace(0.2, 3, fill.BINS)), "whole": S(whole=True, drive=100, smooth=0),
             "whole, frozen, movement 100 %": S(whole=True, drive=150, lows=6, movement=100, curve=CURVE), "whole, 4x, dark": S(whole=True, drive=30, tone=10, quality=4),
             "150 % drive": S(drive=150), "200 % drive, 4x": S(drive=200, quality=4, curve=CURVE)}

    start = SR  # the first second is still a bit different: Python knows what comes before the start
    amounts = (50, 100, 150, 190, 200)
    with ProcessPoolExecutor(10) as pool:
        results = [pool.submit(both, program, x, y, s) for s in cases.values()]
        moves = [pool.submit(move, x, y, movement) for movement in amounts]
        for name, result in zip(cases, results):
            a, b = result.result()
            d = level((a - b)[start:]) - level(a[start:])
            check(f"1. {name}: difference between C++ and Python (dB)", f"{d:.0f}", d < -40)
        moves = [m.result() for m in moves]

    for name, s in (("normal", S()), ("frozen", S(curve=CURVE)), ("full drive", S(drive=100, smooth=0, curve=CURVE)),
                    ("more lows", S(lows=8, curve=CURVE))):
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
    full, most = (fill.fill(x, y, S(drive=d)) for d in (100, 200))
    d = level(most) - level(full)
    check("2. How much louder 200 % drive is than 100 % (dB)", f"{d:.1f}", abs(d - fill.LOUDER) < 1.5)
    for drive in (30, 100, 200):
        d = level(fill.fill(x, y, S(whole=True, drive=drive))[SR:]) - level(x[SR:])
        check(f"2. The whole sound with {drive} % drive: level compared to the input (dB)", f"{d:.1f}", abs(d) < 2)
    same = fill.fill(x, x, S())
    check("2. No holes, no fill: largest sample", f"{np.abs(same).max():.1g}", np.abs(same).max() < 1e-9)

    for s in (S(), S(movement=100)):
        normal = run(program, x, y, s)[0]
        double = run(program, resample(x, SR, 2 * SR), resample(y, SR, 2 * SR), s, 2 * SR)[0]
        d = level((resample(double, 2 * SR, SR)[: len(x)] - normal)[start:-start]) - level(normal[start:-start])
        check(f"3. Movement {s.movement} %: difference at 96 kHz (dB)", f"{d:.0f}", d < -30)
    whole = len(x) // fill.HOP * fill.HOP  # the grain also depends on where the steps of 512 samples begin
    a, b = x[:whole], y[:whole]
    twice, late = run(program, np.tile(a, 2), np.tile(b, 2), S(movement=100))[0][whole:], run(program, a, b, S(movement=100), time=whole)[0]
    normal = run(program, a, b, S(movement=100))[0]
    d = level((twice - late)[2 * start : -start]) - level(late[2 * start : -start])
    other = level((normal - late)[2 * start : -start]) - level(late[2 * start : -start])
    check("3. Difference when it starts later at the same place / at another place (dB)", f"{d:.0f} / {other:.0f}", d < -20 and other > -10)

    for movement, (low, high, grain, after) in zip(amounts, moves):
        check(f"4. Movement {movement} %: correlation of left and right at 1000 / 2500 Hz, grain compared to the fill / after the music (dB)",
              f"{low:.2f} / {high:.2f}, {grain:.0f} / {after:.0f}", after < -40 and (movement > 150 or high < low))

    for rate, quality in ((SR, 1), (SR, 2), (SR, 4), (2 * SR, 4)):
        a, b = (np.tile(resample(v, SR, rate), 5) for v in (x, y))
        load = run(program, a, b, S(quality=quality, movement=100), rate, 64 * rate // SR)[1]
        check(f"5. Load at {rate} Hz with {quality}x, average / slowest 1 of 1000 / worst of 1.3 ms pieces (%)",
              " / ".join(f"{v:.0f}" for v in load), load[0] < 15)
    if not all(good):
        sys.exit("Something is wrong.")


if __name__ == "__main__":
    main()
