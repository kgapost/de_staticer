"""Score a removal method on the test audio with three numbers.

    python measure.py                 score "do nothing" (the starting point)
    python measure.py my_results/     score processed files with the same names

    removed   How much of the static problem can no longer be heard above the music, in %.
              0 = nothing, 100 = all of it. Quiet moments count as much as loud ones,
              because a quiet static tone disturbs most when the music is quiet.
    lost      How much the music was turned down at the frequencies of the problem, in dB.
              Lower is better. This catches methods that simply cut everything.
    error     Everything that differs from the clean audio, compared with the music, in dB.
              Lower is better. If it is higher than for "do nothing", the method did more
              harm than good.

A delay in the output is measured and corrected first.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from wav import read_wav

WINDOW = 4096
HOP = 1024
QUIETEST_DB = 80.0  # sound this far below the loudest music is not heard
SPOT_DB = 3.0  # a spot is a moment and frequency where the problem is this much too loud
MUSIC_DB = 50.0  # music this far below the loudest music still counts as music
MAX_DELAY_S = 1.0


def spectrogram_db(x):
    x = np.pad(x, WINDOW // 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP]
    return 20 * np.log10(np.abs(np.fft.rfft(frames * np.hanning(WINDOW), axis=1)) + 1e-9)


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


def score(clean, problem, output, sr):
    """Return {"removed", "lost", "error", "delay_ms"}. The first two are None for clean files."""
    delay = find_delay((clean, problem), output, sr)
    output = align(output, delay, len(clean))
    difference = np.sum((output - clean) ** 2) / np.sum(clean**2)
    result = {"removed": None, "lost": None, "error": float(10 * np.log10(difference + 1e-10)),
              "delay_ms": 1000 * delay / sr}

    c, x, y = spectrogram_db(clean), spectrogram_db(problem), spectrogram_db(output)
    loudest = c.max()
    heard = np.maximum(c, loudest - QUIETEST_DB)
    spots = x - heard > SPOT_DB
    if not spots.any():
        return result
    left = np.sum(np.maximum(y - heard, 0)[spots])
    result["removed"] = float(100 * (1 - left / np.sum((x - heard)[spots])))
    # Music at the frequencies where the problem lives, also while they overlap.
    music = (c > loudest - MUSIC_DB) & (spots.mean(axis=0) > 0.05)
    if music.any():
        result["lost"] = float(np.mean(np.clip(c - y, 0, 60)[music]))
    return result


def score_folder(audio_dir, results_dir):
    """Yield (case, scores). Scores are None when the processed file is missing."""
    answers = json.loads((audio_dir / "answers.json").read_text(encoding="utf-8"))
    for case in answers:
        path = results_dir / f"{case['name']}.wav"
        if not path.exists():
            yield case, None
            continue
        clean, sr = read_wav(audio_dir / f"{case['clean_name']}.wav")
        problem, _ = read_wav(audio_dir / f"{case['name']}.wav")
        output, output_sr = read_wav(path)
        if output_sr != sr:
            raise ValueError(f"{path}: sample rate is {output_sr}, expected {sr}")
        yield case, score(clean, problem, output, sr)


def average(scores, key):
    values = [s[key] for s in scores if s[key] is not None]
    return float(np.mean(values)) if values else None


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

    def row(name, s):
        cells = "".join(f"{'-':>9}" if s[k] is None else f"{s[k]:9.1f}"
                        for k in ("removed", "lost", "error", "delay_ms"))
        print(f"{name:<20}{cells}")

    missing, groups = 0, {}
    print(f"{'case':<20}{'removed%':>9}{'lost dB':>9}{'error dB':>9}{'delay ms':>9}")
    for case, s in score_folder(args.audio, args.results or args.audio):
        if s is None:
            missing += 1
            print(f"{case['name']:<20}  file missing")
        else:
            row(case["name"], s)
            groups.setdefault(case["problem"], []).append(s)
    print("\naverages")
    for problem, scores in groups.items():
        row(problem, {k: average(scores, k) for k in ("removed", "lost", "error", "delay_ms")})
    print("\nremoved: higher is better.  lost, error: lower is better.")
    if missing:
        sys.exit(f"{missing} file(s) missing: these results are not complete.")


if __name__ == "__main__":
    main()
