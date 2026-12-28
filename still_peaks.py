"""Method 1: find peaks that stay still while the notes move, and cut only the extra amount.

    python still_peaks.py                        cleans test_audio/ into results/still_peaks/
    python still_peaks.py my_audio/ my_output/   cleans every WAV file in a folder

It only listens to the audio. It never reads answers.json. The output is mono.

Added tones:  found where the music is quietest, then subtracted.
Resonances:   found by comparing each frequency with its neighbours at the same moment,
              over many different notes. Then an exactly opposite EQ is applied.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from filters import apply_resonances
from wav import read_wav, write_wav

WINDOW = 4096
HOP = 1024
MIN_SECONDS = 2  # shorter audio does not have enough notes to compare
LOW, HIGH = 200.0, 9000.0  # where we look for problems, in Hz

EMPTY = 1e-5  # a pause 50 dB quieter than the music has nothing to repair
MIN_PAUSE = 0.25  # seconds

SAME_NOTE = 0.5  # moving notes score below 0.2 here, one long note above 0.9

# Tones
TONE_PEAK_DB = 10.0  # how far a tone must stand out in the quiet moments
TONE_PRESENT = 0.9  # share of the time it must be there
TONE_CHANGE = 0.3  # how much its level and phase may differ between moments
MIN_TONE_DB = -60.0  # quieter than this, next to the music, is not worth touching
MAX_CANDIDATES = 20

# Resonances
HIGHEST_RESONANCE = 6000.0
LOWEST_RESONANCE = 500.0  # below this, the harmonics of repeated notes look the same
MIN_GAIN_DB = 7.0
MIN_NOTES = 3  # this many different harmonics must agree
MIN_FIT = 0.25  # share of the evidence near the peak that the cut must explain
MIN_EACH_DB = 1.0
MAX_GAIN_DB = 21.0  # more than this is not a believable resonance
MIN_EVIDENCE_DB = 4.0  # clean music rarely reaches this
NARROWEST_HZ = 15.0  # narrower than this looks like a repeated note
MAX_RESONANCES = 8


def spectrogram_db(x):
    x = np.pad(x, WINDOW // 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP]
    return 20 * np.log10(np.abs(np.fft.rfft(frames * np.hanning(WINDOW), axis=1)) + 1e-9)


def find_playing(x, sr):
    """False in empty pauses, true everywhere else, for every sample.

    The static of an amp often stops in a pause too. Without this, it would not be "always there".
    """
    step = int(0.005 * sr)
    count = len(x) // step
    power = np.mean(x[: count * step].reshape(-1, step) ** 2, axis=1)
    music = np.mean(power[power >= 1e-3 * np.mean(power)])
    empty = np.pad((power < EMPTY * music).astype(int), 1)
    playing = np.ones(len(x), bool)
    for start, end in zip(np.flatnonzero(np.diff(empty) == 1), np.flatnonzero(np.diff(empty) == -1)):
        if end - start >= MIN_PAUSE / 0.005:
            playing[start * step : len(x) if end == count else end * step] = False
    return playing


def without_pauses(playing, first, step, count):
    """Which of count windows, the first one starting at sample first, do not touch a pause."""
    before = np.concatenate([[0], np.cumsum(~playing)])
    start = first + step * np.arange(count)
    return before[np.clip(start + WINDOW, 0, len(playing))] == before[np.clip(start, 0, len(playing))]


def harmonic_pattern(level, sr):
    """The fine pattern of peaks in each row, without its loudness or tone colour."""
    freqs = np.fft.rfftfreq(WINDOW, 1 / sr)
    pattern = level[:, (freqs > 200) & (freqs < 3000)]
    total = np.cumsum(np.pad(pattern, ((0, 0), (13, 12)), mode="edge"), axis=1)
    pattern = pattern - (total[:, 25:] - total[:, :-25]) / 25
    return pattern / (np.linalg.norm(pattern, axis=1, keepdims=True) + 1e-9)


def is_one_long_note(x, sr, playing):
    """True if the pattern of harmonics is still the same a few seconds later.

    Then the notes do not move, and a still peak is probably just part of the note.
    """
    pattern = harmonic_pattern(spectrogram_db(x)[2:-2], sr)
    use = without_pauses(playing, 2 * HOP - WINDOW // 2, HOP, len(pattern))
    alike = []
    for seconds in (1.5, 2.5, 3.5, 5.0):
        gap = int(seconds * sr / HOP)
        both = use[gap:] & use[:-gap]
        if both.any():
            alike.append(np.median(np.sum(pattern[gap:] * pattern[:-gap], axis=1)[both]))
    return bool(alike) and np.median(alike) > SAME_NOTE


# ---------- added tones ----------

def loudness_curve(x, sr):
    """How loud the audio is from moment to moment (average 1)."""
    m = int(0.1 * sr)
    total = np.cumsum(np.pad(x**2, (m // 2 + 1, m - m // 2 - 1)))
    curve = np.sqrt(np.maximum(total[m - 1 :] - np.pad(total, (1, 0))[: -m], 0)[: len(x)])
    return curve / (np.sqrt(np.mean(curve**2)) + 1e-12)


def steady_peaks(x, sr, one_long_note, playing):
    """Narrow peaks that are always there, or stand out when the music pauses.

    The harmonics of one long note are always there too. So in that case only a real
    pause can show what does not belong to it.
    """
    freqs = np.fft.rfftfreq(WINDOW, 1 / sr)
    level = spectrogram_db(x)[2:-2]
    use = without_pauses(playing, 2 * HOP - WINDOW // 2, HOP, len(level))
    centres = np.minimum(np.arange(2, 2 + len(level)) * HOP, len(x) - 1)[use]
    level = level[use]

    def peaks_of(spectrum):  # (how far it stands out, bin), strongest first
        found = []
        for i in np.flatnonzero((freqs > LOW) & (freqs < HIGH)):
            if spectrum[i] == spectrum[i - 3 : i + 4].max():
                height = spectrum[i] - np.median(spectrum[max(0, i - 24) : i + 25])
                if height > TONE_PEAK_DB:
                    found.append((height, i))
        return sorted(found, reverse=True)[:MAX_CANDIDATES]

    # A few loud tones do not change this level, but the many harmonics of a note do.
    fullness = np.percentile(level[:, (freqs > 100) & (freqs < 5000)], 80, axis=1)
    order = np.argsort(fullness)[: max(8, len(level) // 50)]
    quiet = np.median(level[order], axis=0)
    # Some tones follow the loudness of the music. Relative to it, they are steady.
    loud = 20 * np.log10(loudness_curve(x, sr)[centres] + 1e-3)
    relative = (level - loud[:, None])[loud > -30]

    if one_long_note:
        # In a real pause the pattern of the note is gone. In a fade-out it is still there.
        now, usual = harmonic_pattern(np.array([quiet, np.median(level, axis=0)]), sr)
        sources = [(level, quiet)] if np.sum(now * usual) < SAME_NOTE else []
    else:
        sources = [(level, quiet)] + [(v, np.percentile(v, 5, axis=0)) for v in (level, relative)]
    bins = []
    for values, spectrum in sources:
        for _, i in peaks_of(spectrum):
            present = np.mean(values[:, i - 1 : i + 2].max(axis=1) > spectrum[i] - 6)
            if present > TONE_PRESENT and all(abs(i - j) > 2 for j in bins):
                bins.append(i)
    return [freqs[i] for i in bins]


def cut_in_frames(x):
    return np.lib.stride_tricks.sliding_window_view(x, WINDOW)[:: WINDOW // 8] * np.hanning(WINDOW)


def fit_tone(frames, curve, sr, freq, use):
    """Exact frequency, level and phase of a tone near freq, or None.

    Its level is either constant, or it follows the loudness curve of the music.
    Only the frames in use count.
    """
    n = np.arange(WINDOW)
    times = np.arange(len(frames))[use] * (WINDOW // 8) / sr
    frames = frames[use]
    bin_hz = sr / WINDOW
    # What is heard at freq and at four neighbours, frame by frame.
    around = freq + bin_hz * np.array([0, -7, -5, 5, 7])
    angle = 2 * np.pi * np.outer(n, around) / sr
    heard = (frames @ np.cos(angle) - 1j * (frames @ np.sin(angle))) / np.hanning(WINDOW).sum()
    z = heard[:, 0] * np.exp(-2j * np.pi * freq * times)

    # Trust the moments in which the neighbouring frequencies are quiet.
    noise = np.sum(np.abs(heard[:, 1:]) ** 2, axis=1)
    weight = 1 / (noise + 1e-3 * np.median(noise) + 1e-20)
    weight /= weight.sum()
    odd = times.astype(int) % 2 == 1
    best = None
    for follow in (False, True):
        shape = curve[np.round(times * sr).astype(int) + WINDOW // 2] if follow else np.ones(len(z))
        pull = weight * shape * z
        offset = 0.0
        for reach, step in ((bin_hz, 0.02), (0.03, 0.001)):
            tries = offset + np.arange(-reach, reach + step, step)
            strength = np.abs(np.exp(-2j * np.pi * np.outer(tries, times)) @ pull)
            offset = tries[np.argmax(strength)]
        turned = z * np.exp(-2j * np.pi * offset * times)

        def level_of(m):
            return np.sum((weight * shape * turned)[m]) / (np.sum((weight * shape**2)[m]) + 1e-30)

        amplitude = level_of(slice(None))
        miss = np.sum(weight * np.abs(turned - amplitude * shape) ** 2)
        # Every second must tell the same story: odd and even seconds are measured apart.
        same = abs(level_of(odd) - level_of(~odd)) < TONE_CHANGE * abs(amplitude)
        present = np.mean(np.abs(turned) > 0.5 * np.abs(amplitude) * shape) > TONE_PRESENT
        if same and present and (best is None or miss < best[0]):
            best = (miss, {"type": "tone", "freq": float(freq + offset), "follow": follow,
                           "level": float(2 * abs(amplitude)), "phase": float(np.angle(amplitude))})
    return best and best[1]


def tone_wave(tone, curve, sr):
    wave = tone["level"] * np.cos(2 * np.pi * tone["freq"] * np.arange(len(curve)) / sr + tone["phase"])
    return wave * curve if tone["follow"] else wave


def find_tones(x, sr, one_long_note, playing):
    """Return (tones, audio without them)."""
    curve = loudness_curve(x, sr)
    frames = cut_in_frames(x)
    use = without_pauses(playing, 0, WINDOW // 8, len(frames))
    audible = np.sqrt(2 * np.mean(x[playing] ** 2)) * 10 ** (MIN_TONE_DB / 20)
    tones = [t for t in (fit_tone(frames, curve, sr, f, use) for f in steady_peaks(x, sr, one_long_note, playing))
             if t and t["level"] > audible]
    # Measure each one again with the others taken away.
    waves = [tone_wave(t, curve, sr) * playing for t in tones]  # nothing is subtracted in a pause
    rest = x - sum(waves) if waves else x
    for i, tone in enumerate(tones):
        again = fit_tone(cut_in_frames(rest + waves[i]), curve, sr, tone["freq"], use)
        if again:
            tones[i], new = again, tone_wave(again, curve, sr) * playing
            rest = rest + waves[i] - new
            waves[i] = new
    return tones, rest


# ---------- resonances ----------

def split_moment(row):
    """Positions of the harmonics in one moment, and which bins are far from any harmonic."""
    p = np.flatnonzero((row[1:-1] > row[:-2]) & (row[1:-1] >= row[2:])) + 1
    p = p[(p > 4) & (p < len(row) - 5)]
    near = row[p[:, None] + np.arange(-4, 5)]
    p = p[row[p] - np.maximum(near[:, :4].min(1), near[:, 5:].min(1)) > 8]
    between = np.ones(len(row), bool)
    between[(p[:, None] + np.arange(-3, 4)).ravel()] = False
    return p, between


def collect_evidence(x, sr, playing):
    """Two independent clues, each as (frequency, how much louder than its neighbours in dB).

    1. Harmonics against the other harmonics around them. Each note counts once.
    2. The background between the harmonics.
    """
    freqs = np.fft.rfftfreq(WINDOW, 1 / sr)
    octave = np.log2(np.maximum(freqs, 1))
    first, last = (np.searchsorted(octave, octave + d) for d in (-0.2, 0.2))
    level = spectrogram_db(x)[2:-2]
    level = level[without_pauses(playing, 2 * HOP - WINDOW // 2, HOP, len(level))]
    loudness = level[:, 10:500].max(axis=1)

    harmonic_f, harmonic_v, background = [], [], []
    for row, loud in zip(level, loudness > loudness.max() - 30):
        p, between = split_moment(row)
        count = np.concatenate([[0], np.cumsum(between)])
        total = np.concatenate([[0], np.cumsum(np.where(between, row, 0))])
        near = count[last] - count[first]
        average = (total[last] - total[first]) / np.maximum(near, 1)
        background.append(np.where(between & (near > 8), row - average, np.nan))

        p = p[(freqs[p] > 80) & (freqs[p] < HIGHEST_RESONANCE * 1.3)]
        if not loud or len(p) < 6:
            continue
        a, b, c = row[p - 1], row[p], row[p + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c)
        f, v = (p + shift) * sr / WINDOW, b - 0.25 * (a - c) * shift
        distance = np.abs(np.log2(f[:, None] / f[None]))
        # Small random peaks in the noise are not harmonics. Leave them out.
        real = v > np.max(np.where(distance < 0.5, v[None], -np.inf), axis=1) - 25
        others = np.where((distance < 0.5) & (distance > 0.04) & real, v[None], np.nan)
        enough = real & (np.sum(~np.isnan(others), axis=1) >= 3)
        harmonic_f.append(f[enough])
        harmonic_v.append(v[enough] - np.nanmedian(others[enough], axis=1))

    background = np.array(background)
    heard = np.sum(~np.isnan(background), axis=0) >= 8
    background = (freqs[heard], np.nanmedian(background[:, heard], axis=0))
    if not harmonic_f:
        return [(np.zeros(0), np.zeros(0)), background]

    # One vote per small frequency step, so a repeated note does not win by numbers.
    f, v = np.concatenate(harmonic_f), np.concatenate(harmonic_v)
    step = np.round(np.log(f) / 0.004).astype(int)
    votes = [(np.exp(s * 0.004), np.median(v[step == s]))
             for s, n in zip(*np.unique(step, return_counts=True)) if n >= 3]
    return [tuple(np.array(votes).reshape(-1, 2).T), background]


def peak_shape(distance, gain_db, q):
    """Loudness in dB of an EQ peak, at a distance of log(f / centre)."""
    a = 10 ** (gain_db / 40)
    detune = (2 * np.sinh(distance)) ** 2
    return 10 * np.log10((detune + (a / q) ** 2) / (detune + 1 / (a * q) ** 2))


def seen_shape(distance, gain_db, q):
    """The same peak as the background clue shows it: compared with its neighbours."""
    around = np.linspace(-0.2, 0.2, 21) * np.log(2)
    return peak_shape(distance, gain_db, q) - np.mean(
        peak_shape(distance[..., None] + around, gain_db[..., None], q[..., None]), axis=-1)


def fit_resonance(clues, centres, gains, qs):
    """The EQ peak that explains most evidence: (dB explained, share explained, freq, gain, q)."""
    best = None
    for freq in centres:
        usable = qs[qs <= freq / NARROWEST_HZ]
        near = [np.abs(np.log(f / freq)) < 0.1 for f, _ in clues]
        notes = np.sum(np.abs(np.log(clues[0][0][near[0]] / freq)) < 0.02)
        if notes < MIN_NOTES or len(usable) == 0:
            continue
        gain, q = (m.reshape(-1, 1) for m in np.meshgrid(gains, usable))
        before, parts = 0.0, []
        for (f, v), m, shape in zip(clues, near, (peak_shape, seen_shape)):
            if not m.any():
                continue
            distance = np.log(f[m] / freq)[None]
            # Points near the centre matter most. Both clues weigh the same.
            weight = 1 / (1 + (distance / 0.02) ** 2)
            weight /= weight.sum()
            now = np.sum(weight * np.abs(v[m]), axis=1)
            before = before + now
            parts.append(now - np.sum(weight * np.abs(v[m] - shape(distance, gain, q)), axis=1))
        # Both clues must agree. One loud clue alone is not enough.
        saved = np.where(np.min(parts, axis=0) > MIN_EACH_DB, np.sum(parts, axis=0), 0)
        i = np.argmax(saved)
        if best is None or saved[i] > best[0]:
            best = (float(saved[i]), float((saved / before)[i]), float(freq),
                    float(gain[i, 0]), float(q[i, 0]))
    return best


def find_resonances(x, sr, playing):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty groups are expected
        clues = collect_evidence(x, sr, playing)
    found, tried = [], []
    everywhere = np.exp(np.arange(np.log(LOWEST_RESONANCE), np.log(HIGHEST_RESONANCE), 0.006))
    while len(found) < MAX_RESONANCES and len(tried) < 3 * MAX_RESONANCES:
        centres = [f for f in everywhere if all(abs(np.log(f / t)) > 0.03 for t in tried)]
        rough = fit_resonance(clues, centres, np.array([6.0, 10, 14, 18]), np.array([10.0, 20, 40]))
        if rough is None or rough[0] < MIN_EVIDENCE_DB:
            break
        _, _, freq, gain, q = rough
        _, share, freq, gain, q = fit_resonance(
            clues, freq * np.exp(np.arange(-0.012, 0.0121, 0.001)),
            np.arange(max(3.0, gain - 5), gain + 6), q * 1.15 ** np.arange(-6, 7.0))
        tried.append(freq)
        if MIN_GAIN_DB <= gain <= MAX_GAIN_DB and share >= MIN_FIT:
            found.append({"type": "resonance", "freq": freq, "gain_db": gain, "q": q})
            clues = [(f, v - shape(np.log(f / freq), np.array(gain), np.array(q)))
                     for (f, v), shape in zip(clues, (peak_shape, seen_shape))]
    return found


# ---------- put together ----------

def clean_up(x, sr):
    """Return (cleaned audio, list of what was found)."""
    if len(x) < MIN_SECONDS * sr or not np.any(x):
        return x, []
    playing = find_playing(x, sr)
    if without_pauses(playing, 0, HOP, 1 + (len(x) - WINDOW) // HOP).sum() * HOP < MIN_SECONDS * sr / 2:
        return x, []  # too little music between the pauses
    one_long_note = is_one_long_note(x, sr, playing)
    tones, x = find_tones(x, sr, one_long_note, playing)
    resonances = [] if one_long_note else find_resonances(x, sr, playing)
    if resonances:
        x = apply_resonances(x, resonances, sr, invert=True)
    return x, tones + resonances


def main():
    here = Path(__file__).parent
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", type=Path, nargs="?", default=here / "test_audio")
    parser.add_argument("output", type=Path, nargs="?", default=here / "results" / "still_peaks")
    args = parser.parse_args()
    files = sorted(args.audio.glob("*.wav"))
    if not files:
        sys.exit(f"No WAV files in {args.audio}")
    if args.output.resolve() == args.audio.resolve():
        sys.exit("The output folder must be a different folder.")
    args.output.mkdir(parents=True, exist_ok=True)
    for path in files:
        x, sr = read_wav(path)
        start = time.perf_counter()
        y, found = clean_up(x, sr)
        seconds = time.perf_counter() - start
        write_wav(args.output / path.name, y, sr)
        print(f"{path.name}  ({seconds:.1f} s for {len(x) / sr:.0f} s of audio)")
        for p in found:
            detail = f"-{p['gain_db']:.0f} dB, Q {p['q']:.0f}" if p["type"] == "resonance" else "subtracted"
            print(f"    {p['type']:<10}{p['freq']:8.1f} Hz   {detail}")


if __name__ == "__main__":
    main()
