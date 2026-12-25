"""Score a removal method on the test audio.

    python measure.py                 score "do nothing" (the starting point)
    python measure.py my_results/     score processed files with the same names

What the numbers mean (all in dB):
    removed   how much of the static problem is gone.  0 = nothing, higher is better.
    lost      music cut away around the problem.       0 = all of it, lower is better.
    damage    change to the music everywhere else.     0 = as loud as the music, lower is better.
    delay     how late the output is, in ms. It is corrected before scoring.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from wav import read_wav

WINDOW = 4096
HOP = 1024
LIMIT_DB = 100.0  # perfect results are shown as this, not as infinity
MAX_DELAY_S = 1.0


def spectrum(x):
    """Loudness of each short time and frequency block (time, frequency)."""
    x = np.pad(x, WINDOW // 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP]
    return np.abs(np.fft.rfft(frames * np.hanning(WINDOW), axis=1))


def to_db(ratio):
    limit = 10 ** (LIMIT_DB / 10)
    return round(float(10 * np.log10(np.clip(ratio, 1 / limit, limit))), 6)


def find_delay(references, y, sr):
    """Samples by which y is later than the references (clean and problem audio).

    Only timing is compared, not loudness: a removed resonance changes the loudness,
    and that would shift the answer. The output lies between the two references, so
    matching both keeps the answer exact at either end.
    """
    needed = max(map(len, references)) + len(y)
    size = min(k * 2 ** int(np.ceil(np.log2(needed / k))) for k in (1, 3, 5, 9, 15))  # fast FFT
    y_spectrum = np.fft.rfft(y, size)
    match = np.zeros(size)
    for reference in references:
        cross = y_spectrum * np.conj(np.fft.rfft(reference, size))
        strength = np.abs(cross)
        match += np.fft.irfft(cross / (strength + 1e-6 * strength.max() + 1e-300), size)
    reach = int(MAX_DELAY_S * sr)
    lags = np.concatenate([np.arange(reach + 1), np.arange(-reach, 0)])
    return int(lags[np.argmax(match[lags])])


def align(y, delay, length):
    y = y[delay:] if delay >= 0 else np.pad(y, (-delay, 0))
    return np.pad(y, (0, max(0, length - len(y))))[:length]


def score(clean, problem, output, zones, sr):
    """Compare output with clean. zones: list of [low, high] Hz, or None for everywhere."""
    delay = find_delay((clean, problem), output, sr)
    output = align(output, delay, len(clean))
    c, x, y = spectrum(clean), spectrum(problem), spectrum(output)
    freqs = np.fft.rfftfreq(WINDOW, 1 / sr)

    if zones is None:
        masks = [np.ones(len(freqs), bool)]
    else:
        masks = [(freqs >= low) & (freqs <= high) for low, high in zones]
    outside = ~np.any(masks, axis=0) if masks else np.ones(len(freqs), bool)

    # "Too loud" is leftover problem. "Too quiet" is lost music. Keeping them
    # apart stops a deep cut from getting a good score. Every zone counts equally.
    left, lost = [], []
    for m in masks:
        start = np.sum(np.maximum(x[:, m] - c[:, m], 0) ** 2)
        left.append(np.sum(np.maximum(y[:, m] - c[:, m], 0) ** 2) / start)
        lost.append(np.sum(np.maximum(c[:, m] - y[:, m], 0) ** 2) / np.sum(c[:, m] ** 2))

    result = {"removed": None, "lost": None, "damage": None, "delay_ms": 1000 * delay / sr}
    if masks:
        result["removed"] = 0.0 - to_db(np.mean(left))
        result["lost"] = to_db(np.mean(lost))
    if outside.any():
        c_out, y_out = c[:, outside], y[:, outside]
        result["damage"] = to_db(np.sum((y_out - c_out) ** 2) / np.sum(c_out**2))
    return result


def score_folder(audio_dir, results_dir):
    """Yield (case, scores). Scores are None when the processed file is missing."""
    answers = json.loads((audio_dir / "answers.json").read_text(encoding="utf-8"))
    for case in answers:
        path = results_dir / case["input_file"]
        if not path.exists():
            yield case, None
            continue
        clean, sr = read_wav(audio_dir / case["clean_file"])
        problem, _ = read_wav(audio_dir / case["input_file"])
        output, output_sr = read_wav(path)
        if output_sr != sr:
            raise ValueError(f"{path}: sample rate is {output_sr}, expected {sr}")
        yield case, score(clean, problem, output, case["zones"], sr)


def main():
    here = Path(__file__).parent
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="?", help="folder with processed files")
    parser.add_argument("--audio", type=Path, default=here / "test_audio")
    args = parser.parse_args()
    if not (args.audio / "answers.json").exists():
        sys.exit("No test audio found. Run: python make_test_audio.py")
    if args.results and not args.results.is_dir():
        sys.exit(f"Folder not found: {args.results}")

    def cell(value):
        return f"{'-':>9}" if value is None else f"{value:9.1f}"

    missing = 0
    print(f"{'case':<20}{'removed':>9}{'lost':>9}{'damage':>9}{'delay':>9}")
    for case, s in score_folder(args.audio, args.results or args.audio):
        name = case["name"] + (" *" if case["hard"] else "")
        if s is None:
            missing += 1
            print(f"{name:<20}  file missing")
        else:
            print(f"{name:<20}" + "".join(map(cell, s.values())))
    print("\n* hard case.  removed: higher is better.  lost, damage: lower is better.")
    if missing:
        sys.exit(f"{missing} file(s) missing: these results are not complete.")


if __name__ == "__main__":
    main()
