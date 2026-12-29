"""Check real recordings and prepare them for training.

    python real_audio.py            check all songs and prepare them
    python real_audio.py --check    only check them
    python real_audio.py --louder -0.7   the dirty files are all 0.7 dB quieter

Put the songs here, with the same file name in both folders:

    real_audio/clean/song1.wav      how it should sound
    real_audio/dirty/song1.wav      the same recording with the static

A file that is only in clean/ is useful too: artificial static is added to it.

Both files of a pair must be the same take, in time to the sample, equally loud, and differ
only in the static. The network learns every other difference as well. A constant delay or
volume difference is repaired. Strong resonances can mislead the measured volume by 1 to 3 dB,
so give the difference with --louder if it is known and the same for all songs. Songs that do not fit together are left out.

Some songs are kept away from the training: "check" watches the progress, "test" judges the
result. The choice depends only on the file names.
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

from clean import resample
from hard_audio import KINDS, add_static
from measure import align, find_delay
from wav import read_channels

HERE = Path(__file__).parent
SOURCE, TARGET = HERE / "real_audio", HERE / "training_audio" / "real"
SR = 48000
SHORTEST = 18  # seconds: one training clip for the plugin
GLITCH = 0.02  # seconds of invalid samples that are muted in both files (some plugins start with them)
WINDOW = 4096
SAME_TAKE = 0.8  # how alike the two must be at most frequencies (0 to 1)
MADE = 4  # versions of every song with artificial static


def compare(clean, dirty):
    """How much louder dirty is (dB), and how alike they are (0 to 1), at most frequencies."""
    def frames(x):
        return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, WINDOW)[:: WINDOW // 2] * np.hanning(WINDOW))
    c, d = frames(clean), frames(dirty)
    f = np.fft.rfftfreq(WINDOW, 1 / SR)
    pc, pd, both = np.mean(abs(c) ** 2, 0), np.mean(abs(d) ** 2, 0), np.mean(d * c.conj(), 0)
    use = (f > 80) & (f < 8000) & (pc > pc.max() * 1e-5)
    alike = abs(both) ** 2 / (pc * pd + 1e-30)
    return float(20 * np.log10(np.median(abs(both)[use] / pc[use]))), float(np.median(alike[use]))


def load(path):
    """Return (channels at 48 kHz, first valid sample). Invalid samples at the very start are muted."""
    x, rate = read_channels(path)
    bad = np.flatnonzero(~np.isfinite(x).all(1))
    start = bad[-1] + 1 if len(bad) else 0
    if start > GLITCH * rate:
        raise ValueError("contains invalid samples")
    x = x.copy()
    x[:start] = 0
    if rate < 44100:
        raise ValueError(f"{rate} Hz is too low, it needs at least 44100 Hz")
    return np.stack([resample(c, rate, SR) for c in x.T]), int(np.ceil(start * SR / rate))


def read_pair(clean_path, dirty_path, known=None):
    """Return (list of (dirty, clean) for every different channel, list of remarks)."""
    (clean, muted), remarks = load(clean_path), []
    if clean.shape[1] < SHORTEST * SR:
        raise ValueError(f"only {clean.shape[1] / SR:.0f} s long, it needs at least {SHORTEST} s")
    if not np.any(clean):
        raise ValueError("the clean file is silent")
    dirty = None
    if dirty_path:
        dirty, muted_too = load(dirty_path)
        if len(dirty) != len(clean):
            raise ValueError("one file is mono and the other one stereo")
        delay = find_delay((clean.mean(0),), dirty.mean(0), SR)
        if delay:
            remarks.append(f"repaired a delay of {delay} samples")
        length = min(clean.shape[1], dirty.shape[1] - delay)
        clean = clean[:, :length]
        dirty = np.stack([align(c, delay, length) for c in dirty])
        start = max(muted, muted_too - delay)
        if start > 0:
            clean[:, :start] = dirty[:, :start] = 0
            remarks.append(f"muted {1000 * start / SR:.0f} ms of invalid samples at the start")
        louder, alike = compare(clean.mean(0), dirty.mean(0))
        if alike < SAME_TAKE:
            raise ValueError(f"the two files are not alike ({alike:.2f}): is it the same take, without other effects?")
        louder = louder if known is None else known
        if abs(louder) > 0.1:
            remarks.append(f"repaired a volume difference of {louder:+.1f} dB")
            dirty = dirty / 10 ** (louder / 20)
        change = 10 * np.log10(np.mean((dirty - clean) ** 2) / np.mean(clean**2) + 1e-12)
        remarks.append(f"static {change:.0f} dB compared with the music")
        if change < -60:
            remarks.append("WARNING: almost no difference between the two")
        if change > -3:
            remarks.append("WARNING: the difference is as loud as the music. Is only the static different?")
    if max(np.max(np.abs(x)) for x in (clean, *([] if dirty is None else [dirty]))) > 1.0:
        remarks.append("louder than 0 dB")
    channels = [0] if len(clean) == 1 or np.allclose(clean[0], clean[1], atol=1e-4) else range(len(clean))
    return [(None if dirty is None else dirty[c], clean[c]) for c in channels], remarks


def split(pairs, clean_only=()):
    """Which songs are for "train", "check" and "test". Only pairs can judge the result."""
    order = sorted(pairs, key=lambda n: hashlib.sha256(n.encode()).hexdigest())
    test = max(1, round(0.2 * len(order))) if len(order) >= 3 else 0
    check = max(1, round(0.1 * len(order))) if len(order) >= 3 else 0
    return {n: "test" if i < test else "check" if i < test + check else "train" for i, n in enumerate(order)} \
        | {n: "train" for n in clean_only}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only check the songs")
    parser.add_argument("--louder", type=float, metavar="DB",
                        help="how much louder all dirty files are than the clean ones (normally measured for every song)")
    args = parser.parse_args()
    found = {kind: {p.stem.lower(): p for p in sorted((SOURCE / kind).glob("*")) if p.suffix.lower() == ".wav"}
             for kind in ("clean", "dirty")}
    for name in sorted(set(found["dirty"]) - set(found["clean"])):
        print(f"{name}: LEFT OUT, there is no file with this name in clean/")
    songs, seconds = {}, 0
    for name, path in found["clean"].items():
        try:
            songs[name], remarks = read_pair(path, found["dirty"].get(name), args.louder)
        except ValueError as problem:
            print(f"{name}: LEFT OUT, {problem}")
            continue
        length = len(songs[name][0][1]) / SR
        seconds += length
        kind = "pair" if name in found["dirty"] else "clean only"
        print(f"{name}: {kind}, {length:.0f} s, {len(songs[name])} channel(s). {'. '.join(remarks)}", flush=True)
    if not songs:
        sys.exit(f"No songs that can be used. Put them in {SOURCE / 'clean'} and {SOURCE / 'dirty'}.")
    parts = split([n for n in songs if n in found["dirty"]], [n for n in songs if n not in found["dirty"]])
    print(f"\n{len(songs)} songs, {seconds / 60:.1f} minutes.",
          *(f"\n{part}: {', '.join(sorted(n for n in songs if parts[n] == part)) or '-'}" for part in ("train", "check", "test")))
    if args.check:
        return
    if TARGET.exists():
        shutil.rmtree(TARGET)  # made by this script
    for name, channels in songs.items():
        folder = TARGET / parts[name]
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
        for number, (dirty, clean) in enumerate(channels):
            if dirty is not None:
                np.save(folder / f"{name}_{number}_real.npy", np.stack([dirty, clean]).astype(np.float32))
            for version in range(MADE):
                items = [(KINDS[rng.integers(4)], rng.random() < 0.35) for _ in range(rng.integers(1, 5))]
                made = add_static(clean, None, items, rng)
                np.save(folder / f"{name}_{number}_made{version}.npy", np.stack([made, clean]).astype(np.float32))
    print(f"Prepared in {TARGET}")


if __name__ == "__main__":
    main()
