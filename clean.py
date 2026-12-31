"""Remove static tones and resonances from WAV files.

    python clean.py song.wav                    writes cleaned/song.wav
    python clean.py song.wav riff.wav -o out    several files, into the folder out
    python clean.py my_folder                   every WAV file in a folder
    python clean.py song.wav -m gentle          choose another method
    python clean.py song.wav --strength 50      a weaker correction
    python clean.py song.wav --mix 80           80% cleaned sound and 20% original
    python clean.py song.wav --pause -40        only much quieter moments count as a pause
    python clean.py song.wav --low 200 --high 8000   only reduce between 200 Hz and 8 kHz
    python clean.py song.wav --attack 20        the start of every note passes without reduction
    python clean.py song.wav --emphasis-bell 6 1800 2   reduce twice as much around 1.8 kHz (dB, Hz, Q)
    python clean.py song.wav --fill-drive 50    fill the holes with harmonics of the music
    python clean.py song.wav --auto-gain        about as loud as before
    python clean.py song.wav --freeze           one fixed EQ: the typical reduction of the file
    python clean.py song.wav --listen-removed   also writes cleaned/song_removed.wav

Methods:
    combined     finds and removes still peaks, then the elaborate network (removes the most)
    live         the same with the network of the plugin
    gentle       leaves some static in, but protects the music as well as possible
    gentler      hardly ever changes the music by more than 1 dB, but leaves more static in
    elaborate    only the elaborate network
    still_peaks  only still peaks (the gentlest, hardly touches the music)
    equalizer    removes nothing: the emphasis is an ordinary equalizer
    saturator    removes nothing: the fill settings saturate the whole sound

The settings are the same as in the plugin. In Reaper, "reaper/De-Static (offline).lua" copies
them from the plugin on the track.

Any sample rate works, and stereo stays stereo. The result is a 32-bit float WAV file
with the same length and sample rate.
"""
import argparse
import sys
import time
from dataclasses import replace
from math import gcd
from pathlib import Path

import numpy as np

import fill
import plugin_settings
from wav import read_channels, write_wav

HERE = Path(__file__).parent
SR = 48000  # the networks only know this sample rate
METHODS = ("combined", "live", "gentle", "gentler", "elaborate", "still_peaks", "equalizer", "saturator")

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


def limits(low, high):
    """How much of the reduction every frequency gets, like setRange() in plugin/Cleaner.cpp."""
    f = np.maximum(1, np.fft.rfftfreq(2048, 1 / SR))
    below = 3 * np.log2(low / f) if low > 30 else 0 * f  # it fades out over a third of an octave
    above = 3 * np.log2(f / high) if high < 20000 else 0 * f
    return np.clip(1 - below, 0, 1) * np.clip(1 - above, 0, 1)


def soften(x, y, strength, low=30, high=20000, emphasis=()):
    """Apply only a part of the correction from x to y (both at 48 kHz). 1 is all of it.

    Every correction is scaled in dB: with 0.5, a frequency that was turned down by 30 dB
    is turned down by 15 dB. A mix with the original would leave only 6 dB.
    Outside of low and high (in Hz) nothing is corrected. emphasis: see amounts().
    """
    amount = amounts(strength, low, high, emphasis)
    if np.all(amount == 1) or len(x) == 0:
        return y
    import torch
    from neural import to_audio, to_spectrum, weaken
    before, after = (to_spectrum(torch.from_numpy(np.asarray(v, float))[None]) for v in (x, y))
    return to_audio(weaken(before, after, torch.from_numpy(amount)), len(x))[0].numpy()


def typical_reduction(x, y, pause_db=PAUSE_DB, amount=1):
    """The typical correction from x to y in dB for every frequency, without the pauses.

    It is the one fixed EQ that leaves every frequency exactly as loud as the correction does, if both
    are scaled by "amount" (see amounts()). Like look() in plugin/Reduction.h: change both together."""
    import torch
    from neural import block_powers, music_power, to_spectrum
    if not np.any(x):
        return np.zeros(1025)
    x, y = (torch.from_numpy(np.asarray(v, float))[None] for v in (x, y))
    power = music_power(x[0].numpy(), pause_db)
    music = block_powers(x)[0][0] >= 10 ** (pause_db / 10) * power
    # The small number leaves out what is too quiet to be heard, like decibels() in plugin/Cleaner.cpp.
    before, after = (to_spectrum(v * 0.1 / np.sqrt(power))[0, music].abs() ** 2 + 1e-4 for v in (x, y))
    ratio = after / before
    amount = torch.as_tensor(np.maximum(0.05, amount) * np.ones(1025))
    left = (before * ratio ** torch.where(ratio > 1, amount.clamp(max=1), amount)).sum(0) / before.sum(0)
    return torch.clamp(-10 * torch.log10(left) / amount, 0, 60).numpy()


def fixed_eq(x, reduction, strength, low, high, emphasis=()):
    """Turn every frequency down by the same amount all the time. reduction is in dB."""
    import torch
    from neural import to_audio, to_spectrum
    reduction = np.pad(np.clip(reduction, 0, 60), (0, 1025 - len(reduction)))
    gain = 10 ** (-reduction * amounts(strength, low, high, emphasis) / 20)
    return to_audio(to_spectrum(torch.from_numpy(np.asarray(x, float))[None]) * torch.from_numpy(gain), len(x))[0].numpy()


def band_filter(kind, gain, freq, q):
    """One band of the emphasis: a "low shelf", "bell" or "high shelf". Returns the numbers of the filter above and below the line."""
    a, w = 10 ** (gain / 40), 2 * np.pi * freq / SR
    c, alpha = np.cos(w), np.sin(w) / (2 * q)
    if kind == "bell":
        return (1 + alpha * a, -2 * c, 1 - alpha * a), (1 + alpha / a, -2 * c, 1 - alpha / a)
    way, slope = 1 if kind == "low shelf" else -1, 2 * np.sqrt(a) * alpha
    up, down = a + 1 - way * (a - 1) * c, a + 1 + way * (a - 1) * c
    return ((a * (up + slope), way * 2 * a * (a - 1 - way * (a + 1) * c), a * (up - slope)),
            (down + slope, way * -2 * (a - 1 + way * (a + 1) * c), down - slope))


def emphasis_curve(bands, size):
    """What the bands (kind, gain in dB, frequency, Q) do at size // 2 + 1 frequencies, with the phase."""
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(size))
    curve = np.ones(len(z), complex)
    for band in bands:
        if band[1] != 0:
            above, below = (first + second * z + third * z**2 for first, second, third in band_filter(*band))
            curve *= above / below
    return curve


def amounts(strength, low=30, high=20000, emphasis=()):
    """What the correction of every frequency is multiplied by, in dB. An emphasis of +6 dB makes it twice as strong.

    The same as Amounts in plugin/Reduction.h: change both together."""
    return strength * limits(low, high) * np.abs(emphasis_curve(emphasis, 2048))


def equalize(x, bands):
    """The emphasis as an ordinary equalizer, for one channel at 48 kHz. The same as Equalizer in plugin/Emphasis.h."""
    if all(b[1] == 0 for b in bands) or len(x) == 0:
        return x
    size = 2 ** int(np.ceil(np.log2(len(x) + 4 * SR)))  # some silence at the end, so it does not wrap around
    return np.fft.irfft(np.fft.rfft(x, size) * emphasis_curve(bands, size), size)[: len(x)]


def makeup(before, after, sr):
    """The auto gain: what makes "after" about as loud as "before" for the ear, for all channels (samples, channels) together."""
    def loudness(x):
        return sum(np.sum(np.abs(np.fft.rfft(part * np.hanning(4096))) ** 2 * weight)
                   for c in x.T for part in np.lib.stride_tricks.sliding_window_view(np.pad(c, (0, 4096)), 4096)[::2048])
    f = np.fft.rfftfreq(4096, 1 / sr)
    weight = np.interp(f, np.arange(1025) * SR / 2048, fill.ear(1025))
    old, new = loudness(before), loudness(after)
    return float(np.clip(np.sqrt(old / new), 0.25, 4)) if old > 0 and new > 0 else 1.0


def attack_gate(x, sr, attack):
    """How much of the reduction to apply at every moment (0 to 1). x is (samples, channels).

    The start of every note passes without reduction for "attack" ms. The same as
    plugin/Transients.h: change both together.
    """
    hold, opening, rest = round(attack * sr / 1000), int(0.002 * sr), int(0.05 * sr)
    if hold <= 0:
        return np.ones(len(x))
    low_part, falling, follow = (1 - np.exp(-1 / (t * sr)) for t in (1 / (2 * np.pi * 3000), 0.02, 0.03))
    fall = 1 - falling
    loudest = np.zeros(len(x))
    for channel in x.T:
        low, high = 0.0, []
        for v in channel.tolist():
            low += low_part * (v - low)
            high.append(v - low)
        loudest = np.maximum(loudest, np.abs(high))
    starts, armed, peak, usual, waiting = [], True, 0.0, 0.0, 0
    for i, v in enumerate(loudest.tolist()):
        peak = max(v, peak * fall)
        usual += follow * (peak - usual)
        if armed and i >= waiting and peak > 1.6 * usual and peak > 0.001:
            starts.append(i)
            armed, waiting = False, i + rest
        elif peak < 1.3 * usual or peak <= 0.001:
            armed = True

    gate = np.ones(len(x))
    for start in starts:  # never before the note: the static would be heard alone, like a click
        end = min(start + opening + hold, len(gate))
        before = gate[start - 1] if start else 1
        gate[start:end] = np.maximum(0, before - np.arange(1, end - start + 1) / opening)
        rise = np.arange(1, len(gate[end : end + rest]) + 1) / (0.015 * sr)
        gate[end : end + rest] = np.minimum(1, gate[end - 1] + rise)
    return gate * gate * (3 - 2 * gate)  # round corners


def clean_channel(x, sr, method, model=None, strength=1, pause_db=PAUSE_DB, low=30, high=20000,
                  freeze=False, frozen=None, emphasis=(), filling=None, details=None):
    """Clean one channel of any sample rate.

    freeze applies the typical reduction of the whole file as a fixed EQ. frozen is such an EQ
    from the plugin, in dB. Then the method does not matter. emphasis: the bands for amounts().
    filling is a fill.Settings: the holes are filled with harmonics of the music.
    details gets the result without the fill as "bare".
    """
    original = y = resample(x, sr, SR)

    def back(y):  # only the change is converted back, so everything else stays exactly as it was
        return y if sr == SR else x + resample(y - original, SR, sr)[: len(x)]

    details = {} if details is None else details
    if method in ("equalizer", "saturator"):
        if method == "equalizer":
            y = equalize(y, emphasis)
        elif filling is not None:
            wet = filling.amount / 100 * min(1, filling.drive / fill.FADE)
            y = y + wet * (fill.fill(y, y, replace(filling, whole=True, curve=None)) - y)
        details["bare"] = back(y)
        return details["bare"]
    if frozen is None:
        if method in ("combined", "live", "gentle", "still_peaks"):
            from still_peaks import clean_up
            y = clean_up(y, SR)[0]
        if model is not None:
            y = run_network(y, model, pause_db)
        if freeze:
            frozen = typical_reduction(original, y, pause_db, amounts(strength, low, high, emphasis))
    curve = None
    if frozen is None:
        y = soften(original, y, strength, low, high, emphasis)
    else:
        y = fixed_eq(original, frozen, strength, low, high, emphasis)
        curve = 10 ** (-frozen[: fill.BINS] * amounts(strength, low, high, emphasis)[: fill.BINS] / 20)
    details["bare"] = back(y)
    if filling is None or strength <= 0:
        return details["bare"]
    return back(y + fill.fill(original, y, replace(filling, amounts=amounts(strength, emphasis=emphasis), curve=curve)))


def clean_file(path, target, removed, args, model):
    """Clean one file with the settings in args. Returns (seconds of audio, channels)."""
    x, sr = read_channels(path)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{path}: contains invalid samples")
    curves = [(None, None)] * x.shape[1]
    if args.frozen:
        curves = plugin_settings.frozen_reduction(args.frozen)
        curves = [curves[min(c, len(curves) - 1)] for c in range(x.shape[1])]
    filling = fill.Settings(args.fill_amount, args.fill_drive, args.fill_tone, args.fill_memory, args.fill_smooth, args.fill_width,
                            args.fill_lows, quality=4, movement=args.fill_movement) if args.fill_drive > 0 else None
    parts = [{} for _ in curves]
    y = np.stack([clean_channel(c, sr, args.method, model, args.strength / 100, args.pause, args.low, args.high, args.freeze, curve,
                                emphasis_bands(args), filling and replace(filling, channel=number, memory_of=memory), parts[number])
                  for number, (c, (curve, memory)) in enumerate(zip(x.T, curves))], axis=1)
    cleans = args.method not in ("equalizer", "saturator")
    share = args.mix / 100 * (attack_gate(x, sr, args.attack)[:, None] if cleans else 1)
    y = x + share * (y - x)
    gain = 1.0
    if args.auto_gain and args.method != "saturator":  # the saturator is as loud as before anyway
        gain = makeup(x, x + share * (np.stack([p["bare"] for p in parts], axis=1) - x), sr)
    write_wav(target, gain * y, sr)
    if removed:
        write_wav(removed, x - y, sr)
    return len(x) / sr, x.shape[1]


def emphasis_bands(args):
    shelves = (("low shelf", args.emphasis_low_shelf), ("high shelf", args.emphasis_high_shelf))
    return [("bell", *b) for b in args.emphasis_bell or []] + [(kind, *b) for kind, b in shelves if b]


def load_model(method):
    if method in ("still_peaks", "equalizer", "saturator"):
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


def add_settings(parser):
    """The settings of the plugin."""
    parser.add_argument("-m", "--method", choices=METHODS, default="combined")
    parser.add_argument("--strength", type=float, default=100, metavar="PERCENT",
                        help="how much of every correction is applied, in dB (default: 100)")
    parser.add_argument("--mix", type=float, default=100, metavar="PERCENT",
                        help="share of the cleaned sound, the rest is the original (default: 100)")
    parser.add_argument("--pause", type=float, default=PAUSE_DB, metavar="DB",
                        help="sound this much quieter than the music is a pause: it is cleaned, "
                             "but the network does not learn from it (-60 to -10, default: -30)")
    parser.add_argument("--low", type=float, default=30, metavar="HZ",
                        help="reduce nothing below this frequency (default: 30 = no limit)")
    parser.add_argument("--high", type=float, default=20000, metavar="HZ",
                        help="reduce nothing above this frequency (default: 20000 = no limit)")
    parser.add_argument("--attack", type=float, default=0, metavar="MS",
                        help="the start of every note passes without reduction for this long (0 to 50, default: 0)")
    three = {"nargs": 3, "type": float, "metavar": ("DB", "HZ", "Q")}
    parser.add_argument("--emphasis-bell", action="append", **three,
                        help="reduce more or less in one area: 6 dB makes every correction there twice as strong, -6 dB half as strong "
                             "(-16 to 10 dB, 30 to 20000 Hz, Q 0.3 to 20). Use it again for more bells")
    parser.add_argument("--emphasis-low-shelf", **three, help="the same for everything below a frequency (Q 0.3 to 2, 0.7 is normal)")
    parser.add_argument("--emphasis-high-shelf", **three, help="the same for everything above a frequency (Q 0.3 to 2, 0.7 is normal)")
    for name, normal, text in (("drive", 0, "fill the holes with harmonics of the music: 0 is off, up to 100 they get denser, up to 200 also louder than the music"),
                               ("amount", 100, "how much is filled in"), ("tone", 50, "0 is dark, 100 is bright"),
                               ("memory", 50, "how much the tape and the transformer remember"),
                               ("smooth", 50, "how much short peaks are rounded off"),
                               ("width", 0, "0 fills exactly the holes, more also next to them"),
                               ("movement", 0, "makes the fill live, like a real machine: up to 100 it is subtle, up to 200 clearly audible")):
        parser.add_argument(f"--fill-{name}", type=float, default=normal, metavar="PERCENT", help=f"{text} (default: {normal})")
    parser.add_argument("--fill-lows", type=float, default=0, metavar="DB",
                        help="a very gentle low shelf in front of the saturation of the fill (-8 to 8, default: 0)")
    parser.add_argument("--auto-gain", action="store_true",
                        help="make the result about as loud as the input. The fill does not count")
    parser.add_argument("--freeze", action="store_true",
                        help="apply the typical reduction of the whole file as a fixed EQ")
    parser.add_argument("--frozen", type=Path, metavar="FILE",
                        help="apply the frozen reduction of the plugin, from its saved state (see plugin_settings.py)")


def check_settings(parser, args):
    if not (0 <= args.mix <= 100 and 0 <= args.strength <= 100):
        parser.error("--mix and --strength must be between 0 and 100")
    if not -60 <= args.pause <= -10:
        parser.error("--pause must be between -60 and -10")
    if not 30 <= args.low <= args.high <= 20000:
        parser.error("--low and --high must be between 30 and 20000, and --low must not be above --high")
    if not 0 <= args.attack <= 50:
        parser.error("--attack must be between 0 and 50")
    if not (0 <= args.fill_drive <= 200 and 0 <= args.fill_movement <= 200):
        parser.error("--fill-drive and --fill-movement must be between 0 and 200")
    if not all(0 <= v <= 100 for v in (args.fill_amount, args.fill_tone, args.fill_memory, args.fill_smooth, args.fill_width)):
        parser.error("the settings of the fill must be between 0 and 100")
    if not -8 <= args.fill_lows <= 8:
        parser.error("--fill-lows must be between -8 and 8")
    for kind, gain, freq, q in emphasis_bands(args):
        most = 20 if kind == "bell" else 2
        if not (-16 <= gain <= 10 and 30 <= freq <= 20000 and 0.3 <= q <= most):
            parser.error(f"the {kind} of the emphasis needs -16 to 10 dB, 30 to 20000 Hz and a Q of 0.3 to {most}, in this order")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="+", help="WAV files or folders")
    parser.add_argument("-o", "--output", type=Path, default=Path("cleaned"),
                        help="folder for the results (default: cleaned)")
    add_settings(parser)
    parser.add_argument("--listen-removed", action="store_true",
                        help="also write what was removed (the original minus the result)")
    args = parser.parse_args()
    check_settings(parser, args)

    files = find_files(args.inputs)
    names = [f.name.lower() for f in files]
    if args.listen_removed:
        names += [f"{f.stem}_removed{f.suffix}".lower() for f in files]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        sys.exit(f"Several files would have the same name: {', '.join(twice)}. Clean them one by one.")
    if any(f.resolve().parent == args.output.resolve() for f in files):
        sys.exit("The output folder must be a different folder, so the originals stay safe.")

    model = None if args.frozen else load_model(args.method)
    args.output.mkdir(parents=True, exist_ok=True)
    failed = 0
    for path in files:
        start = time.perf_counter()
        try:
            removed = args.output / f"{path.stem}_removed{path.suffix}" if args.listen_removed else None
            seconds, channels = clean_file(path, args.output / path.name, removed, args, model)
        except (ValueError, OSError) as problem:
            failed += 1
            print(f"FAILED  {problem}", flush=True)
            continue
        print(f"{path.name}: {seconds:.1f} s of audio, {channels} channel(s), "
              f"done in {time.perf_counter() - start:.1f} s -> {args.output / path.name}", flush=True)
    if failed:
        sys.exit(f"{failed} of {len(files)} file(s) could not be cleaned.")


if __name__ == "__main__":
    main()
