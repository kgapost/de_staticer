"""Make test audio: clean guitar-like sound, plus copies with known static problems.

    python make_test_audio.py            writes everything to test_audio/

The result is the same on every run, so scores can be compared over time.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from wav import write_wav

SR = 48000
SECONDS = 12
N = SR * SECONDS
OVERSAMPLE = 4  # the distortion runs at a higher rate, so it adds no aliasing

# The static problems. HELD_F0 is chosen so that a held note has harmonics
# exactly on the middle resonance (20 x 117 Hz) and middle tone (24 x 117 Hz).
HELD_F0 = 117.0
TONES = [  # level is relative to the average level of the clean sound
    {"type": "tone", "freq": 1180.0, "level_db": -26.0},
    {"type": "tone", "freq": 2808.0, "level_db": -28.0},
    {"type": "tone", "freq": 4630.0, "level_db": -30.0},
]
RESONANCES = [
    {"type": "resonance", "freq": 830.0, "gain_db": 12.0, "q": 25.0},
    {"type": "resonance", "freq": 2340.0, "gain_db": 15.0, "q": 35.0},
    {"type": "resonance", "freq": 3970.0, "gain_db": 18.0, "q": 40.0},
]
MIN_ZONE_HZ = 50.0  # half width; about one main lobe of the measuring window


# ---------- building blocks ----------

def peak_response(freqs, sr, freq, gain_db, q):
    """Frequency response of a standard peaking EQ. Negative gain is its exact inverse."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * q)
    z = np.exp(-2j * np.pi * freqs / sr)
    top = (1 + alpha * a) - 2 * np.cos(w0) * z + (1 - alpha * a) * z**2
    bottom = (1 + alpha / a) - 2 * np.cos(w0) * z + (1 - alpha / a) * z**2
    return top / bottom


def apply_resonances(x, resonances, sr=SR, invert=False):
    size = len(x) + sr  # one second of room for the filters to ring out
    freqs = np.fft.rfftfreq(size, 1 / sr)
    spectrum = np.fft.rfft(x, size)
    for r in resonances:
        gain = -r["gain_db"] if invert else r["gain_db"]
        spectrum *= peak_response(freqs, sr, r["freq"], gain, r["q"])
    return np.fft.irfft(spectrum, size)[: len(x)]


def add_tones(x, tones, reference_rms, rng):
    t = np.arange(len(x)) / SR
    out = x.copy()
    for tone in tones:
        amplitude = np.sqrt(2) * reference_rms * 10 ** (tone["level_db"] / 20)
        out += amplitude * np.sin(2 * np.pi * tone["freq"] * t + rng.uniform(0, 2 * np.pi))
    return out


def pluck(f0, seconds, decay, rng):
    """One string note: harmonics that fade, the high ones faster."""
    t = np.arange(int(seconds * SR)) / SR
    note = np.zeros_like(t)
    for k in range(1, int(8000 / f0) + 1):
        note += np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 2 * np.pi)) \
            * np.exp(-t * (1 + 0.15 * k) / decay) / k
    fade = np.minimum(1, np.minimum(t / 0.003, (t[-1] - t) / 0.02))
    return note * fade


def distort(x, drive=8.0):
    """Amp: clipping at a high sample rate, then a simple speaker roll-off."""
    n = len(x)
    up = np.fft.irfft(np.fft.rfft(x), n * OVERSAMPLE) * OVERSAMPLE
    spectrum = np.fft.rfft(np.tanh(drive * up))[: n // 2 + 1] / OVERSAMPLE
    f = np.fft.rfftfreq(n, 1 / SR)
    speaker = 1 / np.sqrt(1 + (f / 5000) ** 8) * (f / 70) ** 2 / (1 + (f / 70) ** 2)
    return np.fft.irfft(spectrum * speaker, n)


# ---------- the clean music (before the amp) ----------

def midi(note):
    return 440 * 2 ** ((note - 69) / 12)


def place(events, rng):
    """events: (start in seconds, length in seconds, decay, [frequencies])"""
    x = np.zeros(N)
    for start, length, decay, freqs in events:
        for f0 in freqs:
            note = pluck(f0, length, decay, rng)
            i = int(start * SR)
            x[i : i + len(note)] += note[: N - i]
    return x


def riff(rng):
    """Single notes that keep moving, with a short rest after every 8 notes."""
    notes = [40, 43, 45, 47, 50, 52, 55, 57, 59, 57, 54, 52, 48, 47, 42, 44,
             40, 47, 51, 53, 56, 58, 49, 46]
    events, t = [], 0.1
    for i, n in enumerate(notes * 2):
        if t + 0.25 > SECONDS - 0.1:
            break
        events.append((t, 0.24, 0.8, [midi(n)]))
        t += 0.25 + (0.4 if i % 8 == 7 else 0)
    return place(events, rng)


def chords(rng):
    """Power chords. The distortion creates extra tones between their notes."""
    roots = [40, 43, 45, 38, 41, 46, 42, 44, 39, 47]
    return place([(0.1 + 1.15 * i, 1.05, 2.0, [midi(r), midi(r + 7), midi(r + 12)])
                  for i, r in enumerate(roots)], rng)


def held(rng):
    """Hard case: one long note with harmonics exactly on a static problem."""
    return place([(0.1, 11.5, 8.0, [HELD_F0])], rng)


SOURCES = {"riff": riff, "chords": chords, "held": held}


# ---------- the test cases ----------

def zones_for(problems):
    """Frequency areas touched by each problem: [low, high] in Hz."""
    zones = []
    for p in problems:
        half = max(MIN_ZONE_HZ, 2.5 * p["freq"] / p["q"]) if "q" in p else MIN_ZONE_HZ
        zones.append([p["freq"] - half, p["freq"] + half])
    return sorted(zones)


def build_cases():
    """Return a list of cases. Each has the audio (clean, input) and the true answer."""
    cases = []
    for index, (source, make) in enumerate(SOURCES.items()):
        rng = np.random.default_rng(1000 + index)
        dry = make(rng)
        dry = dry / np.max(np.abs(dry)) + 0.0005 * rng.standard_normal(N)
        clean = distort(dry)
        rms = np.sqrt(np.mean(clean**2))
        ringing = apply_resonances(clean, RESONANCES)

        versions = {
            "clean": (clean, []),  # nothing to fix: a good method leaves it alone
            "tone": (add_tones(clean, TONES, rms, rng), TONES),
            "resonance": (ringing, RESONANCES),
            "both": (add_tones(ringing, TONES, rms, rng), RESONANCES + TONES),
            "before_amp": (distort(apply_resonances(dry, RESONANCES)), RESONANCES),
        }
        # One shared volume per source, so every version matches the clean file.
        volume = 0.9 / max(np.max(np.abs(audio)) for audio, _ in versions.values())
        for problem, (audio, items) in versions.items():
            cases.append({
                "name": f"{source}_{problem}",
                "source": source,
                "problem": problem,
                "hard": source == "held" or problem == "before_amp",
                "items": items,
                # Distortion spreads a resonance everywhere, so score all frequencies.
                "zones": None if problem == "before_amp" else zones_for(items),
                "clean": clean * volume,
                "input": audio * volume,
            })
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "test_audio")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    manifest = []
    for case in build_cases():
        write_wav(out / f"{case['name']}.wav", case["input"], SR)
        info = {k: v for k, v in case.items() if k not in ("clean", "input")}
        info["input_file"] = f"{case['name']}.wav"
        info["clean_file"] = f"{case['source']}_clean.wav"
        manifest.append(info)
    (out / "answers.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(manifest)} audio files and answers.json to {out}")


if __name__ == "__main__":
    main()
