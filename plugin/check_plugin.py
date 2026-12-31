"""Check the controls of the finished plugin, in a small host. Needs: pip install pedalboard

    python plugin/check_plugin.py path/to/De-Staticer.vst3

1. Outside the range of Low limit and High limit nothing changes, and inside it everything does.
2. With Attack, the start of a note comes through untouched. Later the reduction is back.
   Before the note nothing may change, or the static clicks in the gap.
3. Freeze is a fixed EQ: it does not depend on the loudness, and a saved project keeps it. The tone stays the
   same when one switches it on, also with the fill. After a jump in the song it sounds the same as without.
4. More emphasis means more reduction, and less means less, for every band and in every file. The auto gain
   keeps the loudness, and the plugin can be only an equalizer or only a saturator.
5. The fill is only added where something was removed. Switching it does not click, and it is saved.
6. The methods without a network find what they are made for, leave clean music alone, do not learn from pauses,
   and do the same at 96 kHz and with Freeze.
"""
import sys
from pathlib import Path

import numpy as np
from pedalboard import load_plugin

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from clean import resample
from fill import ear
from filters import apply_resonances
from wav import read_wav

SR = 48000


def plugin(**settings):
    path = Path(sys.argv[1])
    if path.is_dir():  # pedalboard cannot open the folder on Windows
        path = next(path.glob("Contents/x86_64-*/De-Staticer.*"))
    p = load_plugin(str(path))
    p.auto_gain = False  # it would be in the way for most of the checks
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


def song(name):
    return read_wav(HERE.parent / "test_audio" / f"{name}.wav")[0].astype(np.float32)


def loudness(x, rate=SR):
    """About like in LUFS."""
    f = np.fft.rfftfreq(len(x), 1 / rate)
    weight = np.interp(f, np.arange(1025) * SR / 2048, ear(1025))
    return 10 * np.log10(np.sum(np.abs(np.fft.rfft(x)) ** 2 * weight) / len(x) + 1e-20)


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
        a = level(still - sound.astype(np.float32)) - level(sound)
        b = level(run(plugin(strength=0, auto_gain=True, emphasis_bell_1_gain_db=10), sound, rate) - sound.astype(np.float32)) - level(sound)
        check(f"4. Strength 0 at {rate} Hz, without / with emphasis and auto gain: difference from the input (dB)", f"{a:.0f} / {b:.0f}", max(a, b) < -90)

    # Freeze: the same 3 seconds of music again and again, live and frozen. The host keeps the delay in later calls.
    piece = 3 * 47 * 1024
    for name, settings in (("riff2_mixed", {}), ("lead1_mixed", {}), ("riff1_mixed", {"strength": 50}), ("riff2_mixed", {"fill_drive": 150}),
                           ("chords1_resonance", {"fill_drive": 100}), ("riff1_mixed", {"emphasis_bell_3_gain_db": 8, "auto_gain": True})):
        loop = np.tile(song(name)[2 * SR : 2 * SR + piece], 5)
        sounds = []
        for freeze in (False, True):
            p = plugin(**settings)
            run(p, loop[: 3 * piece])
            p.freeze = freeze
            sounds.append(run(p, loop[3 * piece :], reset=False)[8000 : 8000 + piece])
        whole = band(sounds[0], 60, 15000)
        areas = [(f, f * 2) for f in (90, 180, 360, 720, 1440, 2880, 5760)]
        change = max(abs(band(sounds[1], *a) - band(sounds[0], *a)) for a in areas if band(sounds[0], *a) > whole - 30)
        check(f"3. Freeze on {name} {settings or ''}: largest change of the tone (dB)", f"{change:.2f}", change < 0.5)
    for drive, movement in ((0, 0), (100, 0), (200, 0), (150, 100)):
        p = plugin(fill_drive=drive, fill_movement=movement)
        run(p, x)
        p.freeze = True
        run(p, x[:4800], reset=False)
        through, start = run(p, x), 200 * 1024
        jumped = run(p, x[start : start + 3 * SR])
        part = slice(SR // 2, 2 * SR)
        d = level((jumped - through[start : start + 3 * SR])[part]) - level(jumped[part])
        # the movement belongs to the place in the song, and this host does not tell the place
        check(f"3. Frozen, drive {drive} %, movement {movement} %: difference after a jump (dB)", f"{d:.0f}", d < (-80 if movement == 0 else 0))
    p = plugin(function="Saturator", fill_drive=150)
    run(p, x)
    through, jumped = run(p, x), run(p, x[start : start + 3 * SR])
    d = loudness(jumped[part]) - loudness(through[start : start + 3 * SR][part])
    check("3. Saturator: difference of the loudness after a jump (dB)", f"{d:.1f}", abs(d) < 1.5)
    stereo = np.stack([x, 0 * x]).astype(np.float32)  # the right side is silent at first
    p = plugin()
    p(stereo[:, : 5 * SR], SR, buffer_size=480)
    p.freeze = True
    p(stereo[:, :SR], SR, buffer_size=480, reset=False)
    y = p(np.stack([x, x]).astype(np.float32), SR, buffer_size=480)
    check("3. Frozen while the right side was silent: difference of left and right later (dB)", f"{level(y[0] - y[1]):.0f}", level(y[0] - y[1]) < -120)

    # Emphasis, in dB of reduction in the area of the band.
    bands = {"low_shelf": (300, 0.7, 30, 250), "bell_1": (400, 0.5, 250, 600), "bell_2": (1000, 0.5, 600, 1600),
             "bell_3": (2500, 0.5, 1600, 4000), "high_shelf": (4000, 0.7, 5000, 18000)}
    for name, (freq, q, low, high) in bands.items():
        rows = []
        for file in ("riff1_mixed", "riff2_mixed", "chords1_resonance", "lead1_mixed", "lead2_mixed", "chords2_clean"):
            sound = song(file)
            before = band(sound[2 * SR : -SR], low, high)
            rows.append([before - band(run(plugin(**{f"emphasis_{name}_gain_db": g, f"emphasis_{name}_frequency_hz": freq, f"emphasis_{name}_q": q}),
                                           sound)[2 * SR : -SR], low, high) for g in (-16, -6, 0, 6, 10)])
        rows = np.array(rows)
        rising = np.all(np.diff(rows, axis=1) > -0.002)  # in every file
        mean = rows.mean(axis=0)
        check(f"4. Reduction with {name.replace('_', ' ')} at -16 / -6 / 0 / 6 / 10 dB (dB)", " / ".join(f"{v:.2f}" for v in mean),
              rising and mean[0] < 0.7 * mean[2] and mean[4] > 1.1 * mean[2])  # a whistle is mostly gone after 6 dB
    for file, settings in (("riff2_mixed", {}), ("chords1_resonance", {"emphasis_bell_3_gain_db": 10, "emphasis_bell_3_q": 0.3}),
                           ("riff1_mixed", {"function": "Equalizer", "emphasis_bell_2_gain_db": -16, "emphasis_bell_2_q": 0.3}),
                           ("lead1_mixed", {"function": "Equalizer", "emphasis_high_shelf_gain_db": 10, "emphasis_high_shelf_frequency_hz": 1000})):
        sound = song(file)
        off, on = (loudness(run(plugin(auto_gain=g, **settings), sound)[3 * SR : -SR]) - loudness(sound[3 * SR : -SR]) for g in (False, True))
        check(f"4. Loudness of {file} {settings or ''} without / with auto gain (dB)", f"{off:.2f} / {on:.2f}", abs(on) < 0.6)
    for drive in (150, 200):
        for file in ("riff2_mixed", "chords1_resonance"):
            sound = song(file)
            plain, drives = (run(plugin(auto_gain=True, fill_drive=d), sound)[3 * SR : -SR] for d in (0, drive))
            only = run(plugin(auto_gain=True, fill_drive=drive, listen_to_fill=True), sound)[3 * SR : -SR]
            d = level(drives - plain - only) - level(plain)
            check(f"4. The auto gain ignores the fill, {file} with {drive} % drive (dB)", f"{d:.0f}", d < -100)
    for rate, sound in ((SR, x), (2 * SR, np.interp(np.arange(2 * len(x)) / 2, np.arange(len(x)), x))):
        sound, part = sound.astype(np.float32), slice(rate, -rate)
        flat = run(plugin(function="Equalizer"), sound, rate)
        check(f"4. Equalizer without a band at {rate} Hz: difference from the input (dB)", f"{level((flat - sound)[part]):.0f}", level((flat - sound)[part]) < -150)
        out = run(plugin(function="Equalizer", emphasis_low_shelf_gain_db=-16, emphasis_low_shelf_frequency_hz=500), sound, rate)
        d = [band(out[part], *a, rate) - band(sound[part], *a, rate) for a in ((40, 150), (3000, 15000))]
        check(f"4. Equalizer with a low shelf of -16 dB at {rate} Hz: lows / highs (dB)", f"{d[0]:.1f} / {d[1]:.1f}", -16.5 < d[0] < -13 and abs(d[1]) < 0.5)
        nothing = run(plugin(function="Saturator", fill_drive=0), sound, rate) - sound
        check(f"4. Saturator without drive at {rate} Hz: difference from the input (dB)", f"{level(nothing[part]):.0f}", level(nothing[part]) < -150)
        for drive in (50, 200):
            out = run(plugin(function="Saturator", fill_drive=drive), sound, rate)[part]
            d = loudness(out, rate) - loudness(sound[part], rate)
            change = level(out - sound[part]) - level(sound[part])
            check(f"4. Saturator with {drive} % drive at {rate} Hz: loudness / size of the change (dB)", f"{d:.1f} / {change:.0f}", abs(d) < 1 and change > -30)
        p, parts = plugin(fill_drive=150, auto_gain=True, emphasis_bell_2_gain_db=6), []
        run(p, sound[: 2 * rate], rate)
        for i, function in zip(range(0, 6 * rate, rate // 2), ("Equalizer", "Remove static", "Saturator", "Remove static", "Saturator", "Equalizer") * 2):
            p.function = function
            parts.append(run(p, sound[i : i + rate // 2], rate, False))
        steps = [np.abs(np.diff(v)).max() for v in (np.concatenate(parts), run(plugin(function="Saturator", fill_drive=150), sound, rate),
                                                    run(plugin(function="Equalizer", emphasis_bell_2_gain_db=6), sound, rate), sound)]
        check(f"4. Largest step while the function changes at {rate} Hz, compared to the steps of the functions", f"{steps[0] / max(steps[1:]):.2f}", steps[0] < 1.1 * max(steps[1:]))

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
                    emphasis_bell_2_gain_db=5, emphasis_bell_2_q=9, emphasis_bell_3_gain_db=7, function="Saturator", auto_gain=True, emphasis_bell_3_frequency_hz=3000,
                    emphasis_high_shelf_gain_db=-16, emphasis_high_shelf_frequency_hz=5000,
                    fill_amount=80, fill_drive=170, fill_tone=20, fill_memory=90, fill_smooth=10, fill_width=30, fill_low_shelf_db=-5, fill_movement=130,
                    fill_quality_for_playback="Light", fill_quality_for_rendering="High", freeze=True)
    p, again = plugin(**settings), plugin()
    run(p, x[: 2 * SR])
    again.raw_state = p.raw_state
    kept = all(getattr(again, name) == getattr(p, name) and getattr(p, name) != getattr(plugin(), name) for name in settings)
    check("5. Saved and loaded", kept, kept)

    # Notes that move all the time, with a whistle that does not, or with a resonance.
    rng, notes = np.random.default_rng(1), np.zeros(20 * SR)
    t = np.arange(SR // 4) / SR
    for i in range(80):
        pitch = 110 * 2 ** (rng.integers(0, 25) / 12)
        tone = sum(np.sin(2 * np.pi * k * pitch * t + rng.uniform(0, 6)) / k for k in range(1, 30) if k * pitch < 9000)
        notes[i * SR // 4 : (i + 1) * SR // 4] = 0.1 * rng.uniform(0.5, 1) * tone * np.exp(-5 * t) * np.minimum(1, 500 * t)
    notes += 1e-4 * rng.standard_normal(len(notes))
    whistle = notes + 0.004 * np.sin(2 * np.pi * 3111 * np.arange(len(notes)) / SR)
    riff, chords = (apply_resonances(np.tile(song(f), 2).astype(float), [{"freq": 2500, "gain_db": 18, "q": 15}], SR) for f in ("riff1_clean", "chords2_clean"))
    late = slice(10 * SR, 19 * SR)
    for mode, sound, f in (("Peaks", whistle, 3111), ("Peaks", riff, 2500), ("Peaks", chords, 2500), ("Variance", whistle, 3111), ("Covariance", whistle, 3111)):
        name, near, wide = "whistle" if sound is whistle else "resonance", (f - 40, f + 40), (f - 1200, f - 400)
        out = run(plugin(mode=mode), sound)
        less, beside = (band(sound[late], *a) - band(out[late], *a) for a in (near, wide))
        check(f"6. {mode}: {name} / music beside it, reduction (dB)", f"{less:.1f} / {beside:.1f}", less > 6 and abs(beside) < 0.5)
        twice = run(plugin(mode=mode), resample(sound, SR, 2 * SR), 2 * SR)
        d = band(resample(twice, 2 * SR, SR)[late], *near) - band(out[late], *near)
        check(f"6. {mode}: {name}, difference at 96 kHz (dB)", f"{d:.2f}", abs(d) < 0.5)
        # The pause has noise in it, 40 dB below the music. It must not change what was learnt.
        pause = 10 ** (level(sound) / 20 - 2) * rng.standard_normal(10 * SR)
        after = run(plugin(mode=mode), np.concatenate([sound, pause, sound]))[30 * SR :]
        first = slice(SR // 2, 3 * SR)
        kept = band(sound[first], *near) - band(after[first], *near)
        check(f"6. {mode}: {name}, reduction right after 10 s of pause (dB)", f"{kept:.1f}", kept > 0.7 * less)
        p, sounds = plugin(mode=mode), []
        run(p, sound)
        for freeze in (False, True):
            p.freeze = freeze
            sounds.append(run(p, np.tile(sound[late][: 3 * 47 * 1024], 6), reset=False)[-3 * 47 * 1024 :])
        change = band(sounds[1], *near) - band(sounds[0], *near)
        check(f"6. {mode}: {name}, change with Freeze (dB)", f"{change:.2f}", abs(change) < 1)
    for mode in ("Peaks", "Variance", "Covariance"):
        changes = [level((run(plugin(mode=mode), song(f)) - song(f))[4 * SR : -SR]) - level(song(f)) for f in ("riff1_clean", "riff2_clean", "lead1_clean")]
        check(f"6. {mode}: change of clean music (dB)", " / ".join(f"{c:.0f}" for c in changes), max(changes) < -25)
        nothing = level(run(plugin(mode=mode, strength=0), whistle) - whistle.astype(np.float32)) - level(whistle)
        check(f"6. {mode} with Strength 0: difference from the input (dB)", f"{nothing:.0f}", nothing < -90)
    if not good:
        sys.exit("The plugin does not do what its controls say.")


if __name__ == "__main__":
    main()
