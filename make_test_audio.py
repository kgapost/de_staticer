"""Make test audio: guitar-like music, plus copies with known static problems.

    python make_test_audio.py            writes everything to test_audio/

Every piece of music is made from a number (the seed), so the result is the same on
every run. The neural networks train on other seeds and never see the test music.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from filters import apply_resonances
from wav import write_wav

SR = 48000
SECONDS = 10
OVERSAMPLE = 4  # the distortion runs at a higher rate, so it adds no aliasing
STYLES = ("riff", "chords", "lead")
PROBLEMS = ("clean", "steady", "following", "resonance", "mixed")
TAKES = 2  # different pieces of music per style
FIRST_TEST_SEED = 90000  # training must stay below this number
OVERLAP_HZ = 25.0  # a harmonic this close to a static tone overlaps with it


# ---------- the music ----------

def midi(note):
    return 440 * 2 ** ((np.asarray(note, float) - 69) / 12)


def write_song(style, rng, seconds):
    """A list of notes: start time, pitch over time (Hz per sample), fade time, loudness."""
    notes = []
    key = int(rng.integers(40, 47))
    scale = np.array([0, 2, 3, 5, 7, 8, 10, 12, 14, 15, 17, 19])
    beat = 60 / rng.uniform(85, 150)

    def add(start, length, pitch, decay, loud, slide=0.0, vibrato=0.0):
        n = int(min(length, seconds - start) * SR)
        if n < 0.05 * SR:
            return
        t = np.arange(n) / SR
        # The note may slide in from another pitch, and wobble after a moment.
        glide = slide * np.clip(1 - t / 0.18, 0, 1) ** 2
        wobble = vibrato * np.sin(2 * np.pi * rng.uniform(4.5, 6.5) * t) * np.clip(t / 0.4 - 0.4, 0, 1)
        notes.append({"start": int(start * SR), "pitch": midi(pitch + glide + wobble),
                      "decay": decay, "loud": loud})

    t = rng.uniform(0.05, 0.2)
    while t < seconds - 0.1:
        if style == "riff":
            length = beat * rng.choice([0.25, 0.5, 0.5, 1.0])
            muted = rng.random() < 0.5
            if rng.random() > 0.12:  # sometimes a rest
                add(t, length * 0.95, key + rng.choice(scale[:8]), 0.12 if muted else 1.2,
                    rng.uniform(0.6, 1), slide=rng.choice([0, 0, 0, -2]))
        elif style == "chords":
            length = beat * rng.choice([1, 2, 2, 3])
            root = key + rng.choice(scale[:7])
            shape = [(0, 7, 12), (0, 7, 12, 16), (0, 7, 12, 15), (0, 5, 12)][rng.integers(4)]
            for i, step in enumerate(shape):  # strummed: the strings start one by one
                add(t + 0.012 * i, length * 0.97, root + step + rng.normal(0, 0.03), 2.5,
                    rng.uniform(0.6, 1))
        else:
            length = beat * rng.choice([0.5, 1, 1, 2, 3])
            add(t, length * rng.uniform(0.9, 1.05), key + 24 + rng.choice(scale), 3.0,
                rng.uniform(0.6, 1), slide=rng.choice([0, -1, -2, 2, -3]),
                vibrato=rng.choice([0, 0.2, 0.4]))
        t += length
    return notes


def play(notes, rng, seconds):
    """Add the harmonics of every note, with a short pick sound at the start."""
    out = np.zeros(int(seconds * SR), dtype=np.float32)
    for note in notes:
        pitch = note["pitch"]
        t = np.arange(len(pitch), dtype=np.float32) / SR
        phase = 2 * np.pi * np.cumsum(pitch) / SR
        pick = rng.uniform(0.08, 0.25)  # where the string is picked changes its colour
        sound = np.zeros(len(pitch), dtype=np.float32)
        for k in range(1, min(40, int(6000 / pitch.min())) + 1):
            stretch = np.sqrt(1 + 6e-5 * k * k)  # real strings are slightly out of tune
            angle = np.mod(k * stretch * phase + rng.uniform(0, 6.28), 2 * np.pi)
            sound += np.float32(np.sin(np.pi * k * pick) / k) * np.sin(angle.astype(np.float32)) \
                * np.exp(-t * (1 + 0.12 * k) / note["decay"])
        click = rng.standard_normal(len(pitch)) * np.exp(-t / 0.004) * 0.15
        fade = np.minimum(1, np.minimum(t / 0.002, (t[-1] - t) / 0.015))
        i = note["start"]
        out[i : i + len(pitch)] += (note["loud"] * (sound + click) * fade)[: len(out) - i]
    return out / np.max(np.abs(out))


def amplify(dry, rng):
    """A random amp: distortion, speaker colour, a little room and a little hiss."""
    n = len(dry)
    f = np.fft.rfftfreq(n, 1 / SR)
    tight = f**2 / (f**2 + rng.uniform(80, 250) ** 2)
    up = np.fft.irfft(np.fft.rfft(dry) * tight, n * OVERSAMPLE) * OVERSAMPLE
    drive, lean = 10 ** rng.uniform(0.3, 1.4), rng.uniform(0, 0.3)
    bent = np.tanh(drive * up / np.max(np.abs(up)) + lean) - np.tanh(lean)
    spectrum = np.fft.rfft(bent)[: n // 2 + 1] / OVERSAMPLE
    speaker = 1 / np.sqrt(1 + (f / rng.uniform(4000, 6000)) ** 8) * f**2 / (f**2 + 80**2)
    x = np.fft.irfft(spectrum * speaker, n)
    # Wide bumps are the normal colour of a speaker. They are not a problem to remove.
    x = apply_resonances(x, [{"freq": np.exp(rng.uniform(np.log(150), np.log(4500))),
                              "gain_db": rng.uniform(-6, 6), "q": rng.uniform(0.7, 2.5)}
                             for _ in range(4)], SR)
    m = int(0.35 * SR)
    room = rng.standard_normal(m) * np.exp(-np.arange(m) / SR / rng.uniform(0.03, 0.1))
    room *= 10 ** (rng.uniform(-26, -14) / 20) / np.sqrt(np.sum(room**2))
    x = x + np.fft.irfft(np.fft.rfft(x, n + m) * np.fft.rfft(room, n + m), n + m)[:n]
    rms = np.sqrt(np.mean(x**2))
    return x + rms * 10 ** (rng.uniform(-70, -50) / 20) * rng.standard_normal(n)


# ---------- the static problems ----------

def overlap_share(notes, freq, seconds):
    """Share of the time in which a harmonic of the music is on top of freq."""
    step = SR // 100
    hit = np.zeros(int(seconds * 100) + 1, bool)
    for note in notes:
        pitch = note["pitch"][::step]
        distance = np.abs(np.maximum(np.round(freq / pitch), 1) * pitch - freq)
        i = note["start"] // step
        now = hit[i : i + len(pitch)]
        now |= distance[: len(now)] < OVERLAP_HZ
    return float(hit.mean())


def random_tone(notes, rng, seconds, follow):
    """A static tone with harmonics, tuned so that some notes run into it."""
    for _ in range(50):
        note = notes[rng.integers(len(notes))]
        pitch = note["pitch"][rng.integers(len(note["pitch"]))]
        target = pitch * rng.integers(1, 25)
        base = target / rng.integers(1, 3)  # the note hits the first or second harmonic
        if not (300 < target < 5000 and base > 200):
            continue
        share = overlap_share(notes, target, seconds)
        if 0.05 <= share <= 0.8:
            break
    count = int(rng.integers(1, 7))
    freqs = base * np.arange(1, count + 1)
    levels = -rng.uniform(3, 10) * np.arange(count) + rng.normal(0, 2, count)
    keep = freqs < 9000
    freqs, levels = freqs[keep], levels[keep]
    levels += rng.uniform(-40, -20) - 10 * np.log10(np.sum(10 ** (levels / 10)))
    return {"type": "tone", "follow": bool(follow), "freqs": freqs.tolist(),
            "levels_db": levels.tolist(), "overlap": share}


def random_resonance(rng, others=()):
    while True:
        freq = float(np.exp(rng.uniform(np.log(400), np.log(5000))))
        if all(abs(np.log2(freq / r["freq"])) > 0.4 for r in others):
            return {"type": "resonance", "freq": freq, "gain_db": float(rng.uniform(8, 18)),
                    "q": float(rng.uniform(15, 50))}


def loudness_curve(x):
    """How loud the music is from moment to moment (average 1)."""
    m = int(0.08 * SR)
    window = np.hanning(m) / np.sum(np.hanning(m))
    size = len(x) + m
    power = np.fft.irfft(np.fft.rfft(x**2, size) * np.fft.rfft(window, size), size)
    curve = np.sqrt(np.maximum(power[m // 2 : m // 2 + len(x)], 0))
    return curve / np.sqrt(np.mean(curve**2))


def add_problems(clean, items, rng):
    """Resonances boost the music. Tones are added; their level is relative to the music."""
    x = apply_resonances(clean, [i for i in items if i["type"] == "resonance"], SR)
    rms = np.sqrt(np.mean(clean**2))
    t = np.arange(len(clean)) / SR
    for item in items:
        if item["type"] == "tone":
            wave = sum(10 ** (db / 20) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
                       for f, db in zip(item["freqs"], item["levels_db"]))
            x = x + np.sqrt(2) * rms * wave * (loudness_curve(clean) if item["follow"] else 1)
    return x


# ---------- examples ----------

def make_music(seed, style, seconds=SECONDS):
    rng = np.random.default_rng([seed, 0])
    notes = write_song(style, rng, seconds)
    return amplify(play(notes, rng, seconds), rng), notes


def make_problem(clean, notes, seed, problem):
    """Return (audio with the problem, list of what was added)."""
    rng = np.random.default_rng([seed, 1 + PROBLEMS.index(problem)])
    seconds = len(clean) / SR
    items = []
    if problem in ("steady", "following"):
        items = [random_tone(notes, rng, seconds, problem == "following")
                 for _ in range(rng.integers(1, 4))]
    elif problem == "resonance":
        for _ in range(rng.integers(1, 4)):
            items.append(random_resonance(rng, items))
    elif problem == "mixed":
        items = [random_tone(notes, rng, seconds, False), random_tone(notes, rng, seconds, True),
                 random_resonance(rng)]
    return add_problems(clean, items, rng), items


def build_cases():
    """The test set. Each case has the audio (clean, input) and what was added."""
    cases = []
    for s, style in enumerate(STYLES):
        for take in range(TAKES):
            seed = FIRST_TEST_SEED + 100 * s + take
            clean, notes = make_music(seed, style)
            versions = {p: make_problem(clean, notes, seed, p) for p in PROBLEMS}
            # One shared volume, so every version matches the clean file.
            volume = 0.9 / max(np.max(np.abs(x)) for x, _ in versions.values())
            for problem, (x, items) in versions.items():
                cases.append({"name": f"{style}{take + 1}_{problem}", "style": style,
                              "problem": problem, "items": items,
                              "clean_name": f"{style}{take + 1}_clean",
                              "clean": clean * volume, "input": x * volume})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "test_audio")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    answers = []
    for case in build_cases():
        write_wav(out / f"{case['name']}.wav", case["input"], SR)
        answers.append({k: v for k, v in case.items() if k not in ("clean", "input")})
    (out / "answers.json").write_text(json.dumps(answers, indent=2), encoding="utf-8")
    print(f"Wrote {len(answers)} audio files and answers.json to {out}")


if __name__ == "__main__":
    main()
