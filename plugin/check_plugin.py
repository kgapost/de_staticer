"""Check the controls of the finished plugin, in a small host. Needs: pip install pedalboard

    python plugin/check_plugin.py path/to/De-Staticer.vst3

1. Outside the range of Low limit and High limit nothing changes, and inside it everything does.
2. With Attack, the start of a note comes through untouched. Later the reduction is back.
   Before the note nothing may change, or the static clicks in the gap.
3. Freeze is a fixed EQ: it does not depend on the loudness, and a saved project keeps it.
"""
import sys
from pathlib import Path

import numpy as np
from pedalboard import load_plugin

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from wav import read_wav

SR = 48000


def plugin(**settings):
    path = Path(sys.argv[1])
    if path.is_dir():  # pedalboard cannot open the folder on Windows
        path = next(path.glob("Contents/x86_64-*/De-Staticer.*"))
    p = load_plugin(str(path))
    for name, value in settings.items():
        setattr(p, name, value)
    return p


def run(p, x, rate=SR, reset=True):
    return p(np.asarray(x, np.float32)[None], rate, buffer_size=480, reset=reset)[0]


def level(x):
    return 10 * np.log10(np.mean(np.square(x, dtype=float)) + 1e-20)


def band(x, low, high, rate=SR):
    s = np.fft.rfft(x * np.hanning(len(x)))
    f = np.fft.rfftfreq(len(x), 1 / rate)
    return 10 * np.log10(np.sum(np.abs(s[(f >= low) & (f < high)]) ** 2) + 1e-20)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    x = read_wav(HERE.parent / "test_audio" / "riff1_mixed.wav")[0].astype(np.float32)
    good = True

    def check(text, value, passed):
        nonlocal good
        good = good and passed
        print(f"{'ok  ' if passed else 'BAD '} {text}: {value}", flush=True)

    full = run(plugin(), x) - x
    part = run(plugin(low_limit_hz=1000, high_limit_hz=4000), x) - x
    below, above = (band(part, *b) - band(full, *b) for b in ((30, 700), (5700, 20000)))
    inside = band(part - full, 1100, 3600) - band(full, 1100, 3600)
    check("1. Change below / above the range, compared to no range (dB)", f"{below:.0f} / {above:.0f}", max(below, above) < -40)
    check("1. Difference inside the range (dB)", f"{inside:.0f}", inside < -40)

    # Loud notes with a whine that goes on, so there is always something to reduce.
    t = np.arange(8 * SR) / SR
    note = np.sin(2 * np.pi * 220 * t) + 0.5 * np.sign(np.sin(2 * np.pi * 330 * t))
    tune = 0.2 * note * np.exp(-(t % 0.5) * 8) * np.minimum(1, (t % 0.5) * 1000) + 0.01 * np.sin(2 * np.pi * 3111 * t)
    for rate, sound in ((SR, tune), (2 * SR, np.interp(np.arange(16 * SR) / 2 / SR, t, tune))):
        output = run(plugin(attack_ms=30), sound, rate)
        change = output - sound.astype(np.float32)
        early = output - run(plugin(), sound, rate)
        starts = [int(s * rate) for s in np.arange(4, 7.5, 0.5)]
        during = max(level(change[s + int(0.004 * rate) : s + int(0.029 * rate)]) for s in starts)
        later = min(level(change[s + int(0.06 * rate) : s + int(0.4 * rate)]) for s in starts)
        before = max(level(early[s - int(0.02 * rate) : s]) for s in starts)
        check(f"2. Difference from no Attack just before a note, at {rate} Hz (dB)", f"{before:.0f}", before < -150)
        check(f"2. Change from 4 to 29 ms / later, at {rate} Hz (dB)", f"{during:.0f} / {later:.0f}", during < later - 60)

    half = len(x) // 2
    outputs = []
    p = plugin()
    run(p, x[:half])
    p.freeze = True
    run(p, x[:SR], reset=False)
    saved = p.raw_state
    again = plugin()
    again.raw_state = saved
    outputs = [run(q, gain * x[half:]) / gain for q, gain in ((p, 1), (p, 0.1), (again, 1))]
    size = level(outputs[0] - x[half:])
    middle = slice(SR // 2, -SR // 2)
    louder, loaded = (level((o - outputs[0])[middle]) - size for o in outputs[1:])
    check("3. Frozen: size of the change (dB)", f"{size:.0f}", size > -80)
    check("3. Frozen: difference when the music is 20 dB quieter (dB)", f"{louder:.0f}", louder < -60)
    check("3. Frozen: difference after saving and loading (dB)", f"{loaded:.0f}", loaded < -60)
    if not good:
        sys.exit("The plugin does not do what its controls say.")


if __name__ == "__main__":
    main()
