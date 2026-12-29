"""Harder examples for training: more kinds of static, and music with long held notes.

The test set does not use this file. Compared with make_test_audio.py there are:
    more tones at once, both louder and quieter ones
    tones that drift a little in pitch and loudness, or that start or stop halfway
    mains hum and buzz (50 or 60 Hz with many harmonics)
    more, stronger and narrower resonances, also lower and higher ones
    held notes, which are easily mistaken for static
    in a second set: noise, wide bands, tones from 25 Hz to 20 kHz, and subtle static
"""
import numpy as np

import make_test_audio as audio
from filters import apply_resonances

SR = audio.SR


def held_notes(rng, seconds):
    """One or two notes at a time that sound for 2 to 8 seconds, almost without fading."""
    notes, key = [], int(rng.integers(40, 60))
    t = rng.uniform(0.05, 0.5)
    while t < seconds - 0.5:
        length = min(rng.uniform(2, 8), seconds - t)
        time = np.arange(int(length * SR)) / SR
        depth = rng.choice([0, 0, 0.05, 0.3])  # often no vibrato at all
        wobble = depth * np.sin(2 * np.pi * rng.uniform(4, 6.5) * time)
        for step in rng.choice([0, 3, 5, 7, 10, 12, 15], rng.integers(1, 3), replace=False):
            notes.append({"start": int(t * SR), "pitch": audio.midi(key + step + wobble),
                          "decay": rng.uniform(5, 30), "loud": rng.uniform(0.6, 1)})
        t += length * rng.uniform(0.7, 1.1)
    return notes


def make_music(seed, seconds):
    style = (*audio.STYLES, "held")[seed % 4]
    if style != "held":
        return audio.make_music(seed, style, seconds)
    rng = np.random.default_rng([seed, 0])
    notes = held_notes(rng, seconds)
    return audio.amplify(audio.play(notes, rng, seconds), rng), notes


def slow_curve(rng, n):
    """A random curve between about -1 and 1 that changes over several seconds."""
    points = rng.uniform(-1, 1, int(n / SR / rng.uniform(1, 6)) + 2)
    return np.interp(np.linspace(0, len(points) - 1, n), np.arange(len(points)), points)


def tone_anywhere(rng):
    """A tone between 25 Hz and 20 kHz, with up to 5 harmonics. Returns (frequencies, levels)."""
    # Half of them evenly in octaves (many low ones), half evenly in Hz (many high ones).
    first = np.exp(rng.uniform(np.log(25), np.log(19800))) if rng.random() < 0.5 else rng.uniform(25, 19800)
    freqs = first * np.arange(1, rng.integers(1, 7) + 1)
    freqs = freqs[freqs < 19900]
    levels = -rng.uniform(3, 10) * np.arange(len(freqs)) + rng.normal(0, 2, len(freqs))
    return freqs, levels + rng.uniform(-46, -16) - 10 * np.log10(np.sum(10 ** (levels / 10)))


def static_tones(clean, notes, rng, anywhere=False):
    """One tone with harmonics, or hum, as loud as the music would be at 0 dB."""
    n = len(clean)
    if anywhere:
        freqs, levels = tone_anywhere(rng)
    elif rng.random() < 0.25:
        freqs = rng.choice([50.0, 60.0]) * np.arange(1, rng.integers(8, 60))
        levels = -rng.uniform(0.1, 0.7) * np.arange(len(freqs)) + rng.normal(0, 5, len(freqs))
        if rng.random() < 0.5:  # buzz: mostly every second harmonic
            levels[::2] -= 15
        levels += rng.uniform(-40, -18) - 10 * np.log10(np.sum(10 ** (levels / 10)))
    else:
        tone = audio.random_tone(notes, rng, n / SR, False)
        freqs, levels = np.array(tone["freqs"]), np.array(tone["levels_db"]) + rng.uniform(-8, 8)
    drift = rng.uniform(0, 0.003) * slow_curve(rng, n) if rng.random() < 0.3 else np.zeros(n)
    turns = np.cumsum(1 + drift) / SR
    wave = np.zeros(n)
    for f, db in zip(freqs, levels):
        wave += 10 ** (db / 20) * np.sin(2 * np.pi * (f * turns + rng.random()))
    if rng.random() < 0.3:
        wave *= 10 ** (rng.uniform(1, 5) * slow_curve(rng, n) / 20)
    if rng.random() < 0.2:  # starts or stops somewhere
        at = rng.uniform(0.2, 0.8) * n
        ramp = np.clip((np.arange(n) - at) / (0.05 * SR), 0, 1)
        wave *= ramp if rng.random() < 0.5 else 1 - ramp
    if rng.random() < 0.4:
        wave *= audio.loudness_curve(clean)
    return np.sqrt(2) * np.sqrt(np.mean(clean**2)) * wave


def make_hard_example(seed, seconds):
    """Return (audio with static, clean audio)."""
    clean, notes = make_music(seed, seconds)
    rng = np.random.default_rng([seed, 98])
    if rng.random() < 0.1:
        return clean, clean
    tones, resonances = rng.integers(0, 6), []
    for _ in range(rng.integers(0 if tones else 1, 5)):
        found = audio.random_resonance(rng, resonances)
        found.update(gain_db=float(rng.uniform(5, 22)), q=float(np.exp(rng.uniform(np.log(12), np.log(80)))))
        if rng.random() < 0.3:
            found["freq"] = float(rng.choice([rng.uniform(150, 400), rng.uniform(5000, 8000)]))
        resonances.append(found)
    x = apply_resonances(clean, resonances, SR)
    for _ in range(tones):
        x = x + static_tones(clean, notes, rng)
    return x, clean


# ---------- every kind of static, also subtle ----------

KINDS = ("tone", "narrow band", "wide band", "noise")


def noise_band(clean, rng, follow):
    """Noise in a range of 1/12 to 4 octaves, such as a whoosh or hiss."""
    n = len(clean)
    f = np.fft.rfftfreq(n, 1 / SR)
    middle, width = np.exp(rng.uniform(np.log(60), np.log(17000))), np.exp(rng.uniform(np.log(1 / 12), np.log(4)))
    away = np.log2(np.maximum(f, 1) / middle) / (width / 2)
    wave = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.sqrt(1 + away**8), n)
    wave *= np.sqrt(np.mean(clean**2) / np.mean(wave**2)) * 10 ** (rng.uniform(-42, -18) / 20)
    if rng.random() < 0.3:
        wave *= 10 ** (rng.uniform(1, 4) * slow_curve(rng, n) / 20)
    return wave * audio.loudness_curve(clean) if follow else wave


def band(kind, subtle, rng):
    """A boosted frequency range. A wide one is still narrower than the colour of a speaker."""
    wide = kind == "wide band"
    q = np.exp(rng.uniform(np.log(4), np.log(12)) if wide else rng.uniform(np.log(12), np.log(80)))
    gain = rng.uniform(3, 6) if subtle else rng.uniform(6, 15 if wide else 20)
    return {"freq": float(np.exp(rng.uniform(np.log(100), np.log(12000)))), "gain_db": float(gain), "q": float(q)}


def add_static(clean, notes, items, rng):
    """Add static to clean music. items is a list of (kind, subtle).

    For real recordings the notes are not known (None). Then every tone can be anywhere.
    """
    x = apply_resonances(clean, [band(kind, subtle, rng) for kind, subtle in items if "band" in kind], SR)
    for kind, subtle in items:
        if "band" not in kind:
            if kind == "tone":
                wave = static_tones(clean, notes, rng, anywhere=rng.random() < 0.6 or notes is None)
            else:
                wave = noise_band(clean, rng, rng.random() < 0.4)
            x = x + wave * (10 ** (-rng.uniform(12, 28) / 20) if subtle else 1)
    return x


def make_static_example(seed, seconds):
    """Return (audio with 1 to 4 kinds of static, clean audio). About half of it is subtle."""
    clean, notes = make_music(seed, seconds)
    rng = np.random.default_rng([seed, 97])
    if rng.random() < 0.1:
        return clean, clean
    share = 1 if rng.random() < 0.3 else 0.35  # in some files everything is subtle
    items = [(KINDS[rng.integers(4)], rng.random() < share) for _ in range(rng.integers(1, 5))]
    return add_static(clean, notes, items, rng), clean
