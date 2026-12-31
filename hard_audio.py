"""Harder examples for training: more kinds of static, and music with long held notes.

The test set does not use this file. Compared with make_test_audio.py there are:
    more tones at once, both louder and quieter ones
    tones that drift a little in pitch and loudness, or that start or stop halfway
    mains hum and buzz (50 or 60 Hz with many harmonics)
    more, stronger and narrower resonances, also lower and higher ones
    held notes, which are easily mistaken for static
    in a second set: noise, wide bands, tones from 25 Hz to 20 kHz, and subtle static
    in a third set: two instruments at once, and many colours of the sound that are not static
    in a fourth set: pauses, silent or with noise, also before the music
    in a fifth set: an electric bass, clean or distorted, alone or with a guitar
    in a sixth set: guitars from almost clean to crunch, with less distortion than in the other sets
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


# ---------- electric bass ----------

def bass_notes(rng, seconds, picked):
    """A bass line with 4 or 5 strings (from 41 or 31 Hz): mostly the root in even notes, and some runs."""
    key = int(rng.integers(23, 33) if rng.random() < 0.5 else rng.integers(28, 36))
    scale = np.array([0, 0, 0, 0, 3, 5, 7, 7, 10, 12, 12, 15])
    beat, notes = 60 / rng.uniform(80, 180), []
    t, root = rng.uniform(0.05, 0.3), key
    while t < seconds - 0.3:
        if rng.random() < 0.15:
            root = key + int(rng.choice([0, 0, 1, 3, 5, 7, 8]))
        length = beat * rng.choice([0.25, 0.5, 0.5, 0.5, 1, 2, 4], p=[0.15, 0.2, 0.2, 0.2, 0.15, 0.07, 0.03])
        if rng.random() > 0.08:  # sometimes a rest
            n = int(min(length * rng.uniform(0.75, 1), seconds - t) * SR)
            time = np.arange(n) / SR
            slide = rng.choice([0, 0, 0, 0, 0, 0, -2, -5, 2]) * np.clip(1 - time / 0.15, 0, 1) ** 2
            muted = picked and rng.random() < 0.25
            notes.append({"start": int(t * SR), "pitch": audio.midi(root + rng.choice(scale) + slide),
                          "decay": 0.15 if muted else rng.uniform(1.5, 5), "loud": rng.uniform(0.65, 1)})
        t += length
    return notes


def play_bass(notes, rng, seconds, picked):
    """Like play() for the guitar, but with harmonics up to 5 kHz: a low note has far more than 40."""
    out = np.zeros(int(seconds * SR), dtype=np.float32)
    where = rng.uniform(0.05, 0.15) if picked else rng.uniform(0.12, 0.3)
    dull = rng.uniform(2000, 5000) if picked else rng.uniform(500, 2500)  # fingers and old strings are softer
    for note in notes:
        pitch = note["pitch"]
        t = np.arange(len(pitch), dtype=np.float32) / SR
        phase = 2 * np.pi * np.cumsum(pitch) / SR
        sound = np.zeros(len(pitch), dtype=np.float32)
        for k in range(1, int(5000 / pitch.min()) + 1):
            level = np.sin(np.pi * k * where) / k / (1 + (k * pitch.min() / dull) ** 2)
            if abs(level) < 2e-5:
                continue
            angle = np.mod(k * np.sqrt(1 + 3e-5 * k * k) * phase + rng.uniform(0, 6.28), 2 * np.pi)
            sound += np.float32(level) * np.sin(angle.astype(np.float32)) * np.exp(-t * (1 + 0.05 * k) / note["decay"])
        click = rng.standard_normal(len(pitch)) * np.exp(-t / 0.003) * (0.1 if picked else 0.02)
        fade = np.minimum(1, np.minimum(t / 0.003, (t[-1] - t) / 0.02))
        i = note["start"]
        out[i : i + len(pitch)] += (note["loud"] * (sound + click) * fade)[: len(out) - i]
    return out / np.max(np.abs(out))


def amplify_bass(dry, rng, distorted):
    """A bass amp. Distorted like in metal: the lows stay clean, and only the part above them is distorted."""
    n = len(dry)
    f = np.fft.rfftfreq(n, 1 / SR)
    dry = np.fft.irfft(np.fft.rfft(dry) * f**2 / (f**2 + rng.uniform(20, 40) ** 2), n)
    dry = dry / np.max(np.abs(dry))
    x = np.tanh(rng.uniform(0.5, 2) * dry)  # hardly audible warmth, and a little compression
    if distorted:
        split = rng.uniform(100, 500)
        more = audio.OVERSAMPLE
        up = np.fft.irfft(np.fft.rfft(dry) * f**2 / (f**2 + split**2), n * more) * more
        up = up / np.max(np.abs(up))
        lean = rng.uniform(0, 0.4)
        bent = np.tanh(10 ** rng.uniform(0.8, 2) * up + lean) - np.tanh(lean)
        bent = np.fft.rfft(bent)[: n // 2 + 1] / more
        bent = np.fft.irfft(bent * f**2 / (f**2 + (split / 2) ** 2) / np.sqrt(1 + (f / rng.uniform(3500, 8000)) ** 6), n)
        low = np.fft.irfft(np.fft.rfft(x) / (1 + (f / split) ** 2), n)
        x = low / np.std(low) + bent / np.std(bent) * 10 ** (rng.uniform(-6, 6) / 20)
        # The growl of a metal bass: a wide boost of the upper middle. It belongs to the sound.
        x = apply_resonances(x, [{"freq": float(rng.uniform(700, 3000)), "gain_db": float(rng.uniform(2, 10)), "q": 0.8}], SR)
    else:
        x = np.fft.irfft(np.fft.rfft(x) / np.sqrt(1 + (f / rng.uniform(2000, 7000)) ** 4), n)
    x = apply_resonances(x, [{"freq": float(np.exp(rng.uniform(np.log(50), np.log(4000)))),
                              "gain_db": float(rng.uniform(-7, 7)), "q": float(rng.uniform(0.7, 2.5))}
                             for _ in range(4)], SR)
    return x + np.std(x) * 10 ** (rng.uniform(-75, -50) / 20) * rng.standard_normal(n)


def make_bass(seed, seconds, distorted=None):
    """Return (electric bass, notes). Half of them are distorted."""
    rng = np.random.default_rng([seed, 94])
    distorted = rng.random() < 0.5 if distorted is None else distorted
    picked = rng.random() < (0.8 if distorted else 0.4)
    notes = bass_notes(rng, seconds, picked)
    return amplify_bass(play_bass(notes, rng, seconds, picked), rng, distorted), notes


def together(first, second, level):
    """Mix two pieces (audio, notes). The second one is level dB louder than the first one."""
    (a, notes), (b, more) = first, second
    return a + 10 ** (level / 20) * np.sqrt(np.mean(a**2) / np.mean(b**2)) * b, notes + more


def make_bass_example(seed, seconds):
    """Return (audio with static, clean audio): a bass, in a third of the files with a guitar."""
    music = make_bass(seed, seconds)
    rng = np.random.default_rng([seed, 93])
    if rng.random() < 0.33:
        music = together(music, make_music(seed, seconds), rng.uniform(-9, 6))
    clean, notes = music
    if rng.random() < 0.15:
        return clean, clean
    items = [(KINDS[rng.integers(4)], rng.random() < 0.35) for _ in range(rng.integers(1, 5))]
    return add_static(clean, notes, items, rng), clean


# ---------- guitars with less distortion ----------

def amplify_crunch(dry, rng):
    """A guitar amp from almost clean to crunch: soft notes stay clean, and loud ones break up."""
    n = len(dry)
    f = np.fft.rfftfreq(n, 1 / SR)
    tight = f**2 / (f**2 + rng.uniform(60, 130) ** 2)
    treble = np.sqrt(1 + (f / rng.uniform(1200, 3000)) ** 2) / np.sqrt(1 + (f / 7000) ** 2)  # a bright input
    up = np.fft.irfft(np.fft.rfft(dry) * tight * treble, n * audio.OVERSAMPLE) * audio.OVERSAMPLE
    up = up / np.quantile(np.abs(up[:: audio.OVERSAMPLE]), 0.999)
    drive, lean = 10 ** rng.uniform(0, 1), rng.uniform(0, 0.4)
    bent = np.tanh(drive * up + lean) - np.tanh(lean)
    spectrum = np.fft.rfft(bent)[: n // 2 + 1] / audio.OVERSAMPLE
    speaker = 1 / np.sqrt(1 + (f / rng.uniform(4000, 7500)) ** 6) * f**2 / (f**2 + 70**2)
    x = apply_resonances(np.fft.irfft(spectrum * speaker, n),
                         [{"freq": float(np.exp(rng.uniform(np.log(150), np.log(5000)))),
                           "gain_db": float(rng.uniform(-6, 6)), "q": float(rng.uniform(0.7, 2.5))} for _ in range(4)], SR)
    m = int(0.5 * SR)
    room = rng.standard_normal(m) * np.exp(-np.arange(m) / SR / rng.uniform(0.03, 0.15))
    room *= 10 ** (rng.uniform(-26, -10) / 20) / np.sqrt(np.sum(room**2))
    x = x + np.fft.irfft(np.fft.rfft(x, n + m) * np.fft.rfft(room, n + m), n + m)[:n]
    return x + np.std(x) * 10 ** (rng.uniform(-75, -50) / 20) * rng.standard_normal(n)


def make_crunch(seed, seconds):
    """Return (guitar with little distortion, notes)."""
    rng = np.random.default_rng([seed, 92])
    style = (*audio.STYLES, "held")[seed % 4]
    notes = held_notes(rng, seconds) if style == "held" else audio.write_song(style, rng, seconds)
    return amplify_crunch(audio.play(notes, rng, seconds), rng), notes


def make_crunch_example(seed, seconds):
    """Return (audio with static, clean audio): a guitar with little distortion, sometimes with a bass."""
    music = make_crunch(seed, seconds)
    rng = np.random.default_rng([seed, 91])
    if rng.random() < 0.2:
        music = together(music, make_bass(seed, seconds), rng.uniform(-9, 3))
    clean, notes = music
    if rng.random() < 0.15:
        return clean, clean
    items = [(KINDS[rng.integers(4)], rng.random() < 0.35) for _ in range(rng.integers(1, 5))]
    return add_static(clean, notes, items, rng), clean


# ---------- more varied music, and pauses ----------

def make_varied_example(seed, seconds):
    """Return (audio with static, clean audio). The music itself sounds different in every file.

    It has its own wide boosts and cuts (q up to 3). They belong to the sound, so they are in the
    clean audio too. The boosts of static are narrower (q from 4).
    """
    clean, notes = make_music(seed, seconds)
    rng = np.random.default_rng([seed, 96])
    if rng.random() < 0.5:  # a second instrument
        other = (make_bass, make_crunch, make_music)[rng.integers(3)](seed + 20001, seconds)
        clean, notes = together((clean, notes), other, rng.uniform(-12, 0))
    colour = [{"freq": float(np.exp(rng.uniform(np.log(100), np.log(10000)))),
               "gain_db": float(rng.uniform(-9, 9)), "q": float(rng.uniform(0.7, 3))}
              for _ in range(rng.integers(1, 7))]
    clean = apply_resonances(clean, colour, SR)
    if rng.random() < 0.25:  # nothing to repair, more often than in the other sets
        return clean, clean
    items = [(KINDS[rng.integers(4)], rng.random() < 0.35) for _ in range(rng.integers(1, 5))]
    return add_static(clean, notes, items, rng), clean


def play_and_pause(n, rng):
    """A curve that is 1 for 1.5 to 8 seconds of music, then 0 for 0.4 to 5 seconds of pause, and so on."""
    curve, at, playing = np.zeros(n), 0, rng.random() < 0.75
    while at < n:
        end = at + int(SR * (rng.uniform(1.5, 8) if playing else rng.uniform(0.4, 5)))
        curve[at:end] = playing
        at, playing = end, not playing
    fade = int(SR * rng.uniform(0.005, 0.08))
    return np.clip(np.convolve(curve, np.ones(fade) / fade, "same"), 0, 1)


def make_pauses_example(seed, seconds):
    """Return (audio with static, clean audio). In most files the static stops in the pauses too."""
    clean, notes = {0: make_bass, 1: make_crunch}.get(seed % 5, make_music)(seed, seconds)
    rng = np.random.default_rng([seed, 95])
    curve = play_and_pause(len(clean), rng)
    items = [(KINDS[rng.integers(4)], rng.random() < 0.35) for _ in range(rng.integers(1, 5))]
    x = clean if rng.random() < 0.1 else add_static(clean, notes, items, rng)
    x, quiet = x * curve, clean * curve
    if rng.random() < 0.25:  # one more tone, which goes on in the pauses
        x = x + static_tones(clean, notes, rng, anywhere=rng.random() < 0.6)
    if rng.random() < 0.5:  # the noise of the room is not static
        noise = rng.standard_normal(len(clean)) * np.sqrt(np.mean(clean**2)) * 10 ** (rng.uniform(-70, -40) / 20)
        x, quiet = x + noise, quiet + noise
    return x, quiet
