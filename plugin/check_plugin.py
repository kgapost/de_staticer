"""Check the controls of the finished plugin, in a small host. Needs: pip install pedalboard

    python plugin/check_plugin.py path/to/De-Staticer.vst3

1. Outside the range of Low limit and High limit nothing changes, and inside it everything does.
2. With Attack, the start of a note comes through untouched. Later the reduction is back.
   Before the note nothing may change, or the static clicks in the gap.
3. Freeze is a fixed EQ: it does not depend on the loudness, and a saved project keeps it.
4. Emphasis comes and goes without a trace when nothing is removed, also while its settings move.
5. The fill is only added where something was removed. Switching it does not click, and it is saved.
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
    for rate, sound in ((SR, x), (2 * SR, np.interp(np.arange(2 * len(x)) / 2, np.arange(len(x)), x))):
        still = run(plugin(strength=0), sound, rate)
        fixed = [run(plugin(strength=0, emphasis_low_shelf_gain_db=g, emphasis_bell_1_gain_db=g, emphasis_bell_1_frequency_hz=1000, emphasis_bell_1_q=4,
                            emphasis_bell_2_gain_db=-g, emphasis_bell_3_gain_db=g, emphasis_high_shelf_gain_db=g), sound, rate) for g in (16, -16)]
        p, moved = plugin(strength=0), []
        run(p, sound[:4800], rate)
        reference = plugin(strength=0)
        run(reference, sound[:4800], rate)
        for i in range(0, 4 * rate, 4800):
            p.emphasis_bell_1_gain_db, p.emphasis_bell_1_frequency_hz, p.emphasis_bell_1_q = 16 * np.sin(i), 300 + i % 9000, 1 + i / rate
            p.emphasis_bell_2_gain_db, p.emphasis_bell_2_frequency_hz = 16 * np.cos(i), 9000 - i % 7000
            p.emphasis_bell_3_gain_db, p.emphasis_bell_3_frequency_hz = -16 * np.sin(i), 2000 + i % 11000
            p.emphasis_low_shelf_gain_db, p.emphasis_low_shelf_frequency_hz = 10 * np.cos(i / 2), 60 + i % 500
            p.emphasis_high_shelf_gain_db, p.emphasis_high_shelf_q = 10 * np.sin(i / 2), 0.4 + i % 3 / 2
            moved.append(run(p, sound[i : i + 4800], rate, False) - run(reference, sound[i : i + 4800], rate, False))
        a, b = max(level(f - still) for f in fixed) - level(sound), level(np.concatenate(moved)) - level(sound)
        check(f"4. Emphasis +16 and -16 dB / moving, at Strength 0 and {rate} Hz: difference (dB)", f"{a:.0f} / {b:.0f}", max(a, b) < -90)
    normal = run(plugin(), x)
    for name in ("low_shelf", "bell_1", "bell_2", "bell_3", "high_shelf"):
        louder = level(run(plugin(**{f"emphasis_{name}_gain_db": 10}), x) - normal) - level(x)
        check(f"4. The {name.replace('_', ' ')} changes what the network does (dB)", f"{louder:.0f}", louder > -80)

    for rate, sound in ((SR, x), (2 * SR, np.interp(np.arange(2 * len(x)) / 2, np.arange(len(x)), x))):
        normal = run(plugin(), sound, rate)
        filled = run(plugin(fill_drive=50), sound, rate)
        alone = run(plugin(fill_drive=50, listen_to_fill=True), sound, rate)
        end = slice(rate, -rate)
        apart, size = level((filled - normal - alone)[end]) - level(sound), level(alone[end]) - level(sound)
        check(f"5. The fill at {rate} Hz: level / what else changes (dB)", f"{size:.0f} / {apart:.0f}", size > -60 and apart < -100)
        full, most = (level(run(plugin(fill_drive=d, listen_to_fill=True), sound, rate)[end]) for d in (100, 200))
        check(f"5. How much louder 200 % drive is than 100 % at {rate} Hz (dB)", f"{most - full:.1f}", 20 < most - full < 28)
        for text, settings in (("Strength 0", {"strength": 0}), ("Bypass", {"bypass": True})):
            nothing = run(plugin(fill_drive=50, **settings), sound, rate) - sound.astype(np.float32)
            check(f"5. {text} at {rate} Hz: difference from the input (dB)", f"{level(nothing[end]):.0f}", level(nothing[end]) < -150)
        delta = run(plugin(fill_drive=50, delta=True), sound, rate) - run(plugin(delta=True), sound, rate)
        check(f"5. The fill in Delta at {rate} Hz (dB)", f"{level(delta[end]):.0f}", level(delta[end]) < -150)
    for movement in (100, 200):
        a, b = (plugin(fill_drive=100, listen_to_fill=True, fill_movement=movement) for _ in range(2))
        stereo = a(np.stack([x, x]).astype(np.float32), SR, buffer_size=480)
        apart, same = level((stereo[0] - stereo[1])[SR:-SR]) - level(stereo[0][SR:-SR]), np.array_equal(stereo[0], run(b, x))
        check(f"5. Movement {movement} %: difference of left and right (dB) / the same every time", f"{apart:.0f} / {same}", apart > -20 and same)
    p, parts = plugin(fill_movement=100), []
    run(p, x[:4800])
    for i in range(0, 8 * SR, 4800):  # on, off, and other qualities all the time
        p.fill_drive, p.fill_quality_for_playback = 50 * (i % 14400 != 0), ("Light", "High", "Highest")[i // 19200 % 3]
        parts.append(run(p, x[i : i + 4800], reset=False))
    jumps = np.abs(np.diff(np.concatenate(parts))).max() / np.abs(np.diff(x)).max()
    check("5. Largest step while it is switched, compared to the input", f"{jumps:.2f}", jumps < 1.05)
    settings = dict(emphasis_low_shelf_gain_db=3, emphasis_low_shelf_frequency_hz=200, emphasis_low_shelf_q=1.5, emphasis_bell_1_gain_db=-4,
                    emphasis_bell_2_gain_db=5, emphasis_bell_2_q=9, emphasis_bell_3_gain_db=7, emphasis_bell_3_frequency_hz=3000,
                    emphasis_high_shelf_gain_db=-16, emphasis_high_shelf_frequency_hz=5000,
                    fill_amount=80, fill_drive=170, fill_tone=20, fill_memory=90, fill_smooth=10, fill_width=30, fill_low_shelf_db=-5, fill_movement=130,
                    fill_quality_for_playback="Light", fill_quality_for_rendering="High", freeze=True)
    p, again = plugin(**settings), plugin()
    run(p, x[: 2 * SR])
    again.raw_state = p.raw_state
    kept = all(getattr(again, name) == getattr(p, name) and getattr(p, name) != getattr(plugin(), name) for name in settings)
    check("5. Saved and loaded", kept, kept)
    if not good:
        sys.exit("The plugin does not do what its controls say.")


if __name__ == "__main__":
    main()
