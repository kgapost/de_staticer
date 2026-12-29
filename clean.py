"""Remove static tones and resonances from WAV files.

    python clean.py song.wav                    writes cleaned/song.wav
    python clean.py song.wav riff.wav -o out    several files, into the folder out
    python clean.py my_folder                   every WAV file in a folder
    python clean.py song.wav -m gentle          choose another method
    python clean.py song.wav --strength 50      a weaker correction
    python clean.py song.wav --mix 80           80% cleaned sound and 20% original
    python clean.py song.wav --pause -40        only much quieter moments count as a pause
    python clean.py song.wav --listen-removed   also writes cleaned/song_removed.wav

Methods:
    combined     finds and removes still peaks, then the elaborate network (removes the most)
    live         the same with the network of the plugin
    gentle       leaves some static in, but protects the music as well as possible
    gentler      hardly ever changes the music by more than 1 dB, but leaves more static in
    elaborate    only the elaborate network
    still_peaks  only still peaks (the gentlest, hardly touches the music)

Any sample rate works, and stereo stays stereo. The result is a 32-bit float WAV file
with the same length and sample rate.
"""
import argparse
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np

from wav import read_channels, write_wav

HERE = Path(__file__).parent
SR = 48000  # the networks only know this sample rate
METHODS = ("combined", "live", "gentle", "gentler", "elaborate", "still_peaks")

# The networks were trained on short clips and get weaker in long ones. So long audio is
# cut into pieces. Each piece starts earlier, so the network can listen before it counts.
PIECE = 5 * SR
LISTEN = 5 * SR  # without the pauses
LONGEST = 30 * SR  # with the pauses
FADE = SR // 10
PAUSE_DB = -30.0  # sound this much quieter than the music is a pause


def resample(x, old, new):
    """Change the sample rate of one channel, with one long and exact filter."""
    if old == new or len(x) == 0:
        return x
    old, new = old // gcd(old, new), new // gcd(old, new)
    blocks = (len(x) + 2000) // old + 1  # some silence at the end, so it does not wrap around
    spectrum = np.fft.rfft(x, blocks * old)
    size = blocks * new
    out = np.zeros(size // 2 + 1, complex)
    same = min(len(spectrum), len(out))
    out[:same] = spectrum[:same]
    return np.fft.irfft(out, size) * new / old


def run_network(x, model, pause_db=PAUSE_DB):
    """Clean one channel at 48 kHz, piece by piece."""
    import neural

    if not np.any(x):
        return x
    power = neural.music_power(x, pause_db)
    # How much music there is before every moment, in steps of 10 ms.
    step = SR // 100
    steps = np.pad(x, (0, -len(x) % step)).reshape(-1, step)
    music = np.concatenate([[0], np.cumsum(np.mean(steps**2, axis=1) >= 10 ** (pause_db / 10) * power)]) * step
    out = np.zeros(len(x))
    start = 0
    while start < len(x):
        end = min(start + PIECE, len(x))
        if len(x) - end < PIECE // 2:  # no very short piece at the end
            end = len(x)
        first = np.searchsorted(music, music[start // step] - LISTEN, "right") - 1  # after a pause, not before
        first = max(0, first * step, start - LONGEST)
        part = x[first : min(end + FADE, len(x))]
        part = neural.clean_up(part, SR, model, power, pause_db, start - first)
        part = part[start - first :].copy()
        fade = min(FADE, len(part))
        if start > 0:  # from the piece before to this one
            part[:fade] *= np.linspace(0, 1, FADE, endpoint=False)[:fade]
        if end < len(x):
            left = len(part) - (end - start)
            part[end - start :] *= 1 - np.linspace(0, 1, FADE, endpoint=False)[:left]
        out[start : start + len(part)] += part
        start = end
    return out


def soften(x, y, strength):
    """Apply only a part of the correction from x to y (both at 48 kHz). 1 is all of it.

    Every correction is scaled in dB: with 0.5, a frequency that was turned down by 30 dB
    is turned down by 15 dB. A mix with the original would leave only 6 dB.
    """
    if strength == 1 or len(x) == 0:
        return y
    import torch
    from neural import to_audio, to_spectrum, weaken
    before, after = (to_spectrum(torch.from_numpy(np.asarray(v, float))[None]) for v in (x, y))
    return to_audio(weaken(before, after, strength), len(x))[0].numpy()


def clean_channel(x, sr, method, model=None, strength=1, pause_db=PAUSE_DB):
    """Clean one channel of any sample rate."""
    before = resample(x, sr, SR)
    y = before
    if method in ("combined", "live", "gentle", "still_peaks"):
        from still_peaks import clean_up
        y = clean_up(y, SR)[0]
    if model is not None:
        y = run_network(y, model, pause_db)
    y = soften(before, y, strength)
    if sr == SR:
        return y
    # Only the change is converted back, so everything else stays exactly as it was.
    return x + resample(y - before, SR, sr)[: len(x)]


def load_model(method):
    if method == "still_peaks":
        return None
    import neural
    return neural.load("elaborate" if method == "combined" else method)


def find_files(inputs):
    files = []
    for path in inputs:
        if path.is_dir():
            files += sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
        elif path.is_file():
            files.append(path)
        else:
            sys.exit(f"Not found: {path}")
    if not files:
        sys.exit("No WAV files found.")
    return files


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="+", help="WAV files or folders")
    parser.add_argument("-o", "--output", type=Path, default=Path("cleaned"),
                        help="folder for the results (default: cleaned)")
    parser.add_argument("-m", "--method", choices=METHODS, default="combined")
    parser.add_argument("--strength", type=float, default=100, metavar="PERCENT",
                        help="how much of every correction is applied, in dB (default: 100)")
    parser.add_argument("--mix", type=float, default=100, metavar="PERCENT",
                        help="share of the cleaned sound, the rest is the original (default: 100)")
    parser.add_argument("--pause", type=float, default=PAUSE_DB, metavar="DB",
                        help="sound this much quieter than the music is a pause: it is cleaned, "
                             "but the network does not learn from it (-60 to -10, default: -30)")
    parser.add_argument("--listen-removed", action="store_true",
                        help="also write what was removed (the original minus the result)")
    args = parser.parse_args()
    if not (0 <= args.mix <= 100 and 0 <= args.strength <= 100):
        parser.error("--mix and --strength must be between 0 and 100")

    if not -60 <= args.pause <= -10:
        parser.error("--pause must be between -60 and -10")

    files = find_files(args.inputs)
    names = [f.name.lower() for f in files]
    if args.listen_removed:
        names += [f"{f.stem}_removed{f.suffix}".lower() for f in files]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        sys.exit(f"Several files would have the same name: {', '.join(twice)}. Clean them one by one.")
    if any(f.resolve().parent == args.output.resolve() for f in files):
        sys.exit("The output folder must be a different folder, so the originals stay safe.")

    model = load_model(args.method)
    args.output.mkdir(parents=True, exist_ok=True)
    failed = 0
    for path in files:
        start = time.perf_counter()
        try:
            x, sr = read_channels(path)
            if not np.all(np.isfinite(x)):
                raise ValueError(f"{path}: contains invalid samples")
            y = np.stack([clean_channel(c, sr, args.method, model, args.strength / 100, args.pause)
                          for c in x.T], axis=1)
            y = x + args.mix / 100 * (y - x)
            write_wav(args.output / path.name, y, sr)
            if args.listen_removed:
                write_wav(args.output / f"{path.stem}_removed{path.suffix}", x - y, sr)
        except (ValueError, OSError) as problem:
            failed += 1
            print(f"FAILED  {problem}", flush=True)
            continue
        print(f"{path.name}: {len(x) / sr:.1f} s of audio, {x.shape[1]} channel(s), "
              f"done in {time.perf_counter() - start:.1f} s -> {args.output / path.name}", flush=True)
    if failed:
        sys.exit(f"{failed} of {len(files)} file(s) could not be cleaned.")


if __name__ == "__main__":
    main()
