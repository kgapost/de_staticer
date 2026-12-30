"""Fill the holes that the reduction made with harmonics of the music itself.

    fill(before, after, Settings(...)) returns only the sound that belongs into the holes.
    Add it to "after". Both are one channel at 48 kHz.

1. The holes: where, when and how much "after" is quieter than "before".
2. A copy of the cleaned sound gets much deeper holes, so no static is left in it, and less above
   10 kHz (this is never undone: the air comes from the harmonics of lower notes). "lows" makes its
   lows louder or quieter. This needs no opposite later, because step 4 decides how loud the fill is.
3. The copy is saturated by a tape and a transformer, see saturate().
4. Only what falls into the holes is kept. It follows the loudness of the music around the hole and
   never exceeds it. Short peaks and standing tones are turned down.

plugin/Fill.h does exactly the same. Change both together.
"""
from dataclasses import dataclass
from itertools import accumulate

import numpy as np

SR = 48000
WINDOW, HOP, BINS = 2048, 512, 848
LATER = 3  # frames that are known in advance, because the second transform is later than the first
QUIET = 1e-4  # leaves out what is too quiet to be heard, like decibels() in plugin/Cleaner.cpp
LOUDNESS = 0.1  # the loudness of the music after "volume"
PLAYS = 8  # operators with memory in every hysteresis
HALF = 64  # length of the filter for the higher rate, on each side
LATE = 48  # samples that the filters for the higher rates need
BACK = 9  # frames
AHEAD = 96  # samples: 2 ms, to see short peaks before they come
SHELF = 24.0  # dB: how much less above 10 kHz gets into the saturation
FADE = 10  # percent: below this drive the fill also gets quieter, down to nothing at 0
LOWS = 300  # Hz: where the low shelf in front of the saturation does half of its gain
LIFT = 6.0  # dB: how much louder than next to the hole the harmonics may be made
SAFE = 0.8  # the fill stays 1 dB below the music around the hole
EXPAND = 0.35  # how much more the fill moves than the music
STEADY = 12.0  # dB: how much a standing tone is turned down


@dataclass
class Settings:
    """All in percent except lows (dB) and quality, which is 1, 2 or 4 times the sample rate."""
    amount: float = 100
    drive: float = 50
    tone: float = 50
    memory: float = 50
    smooth: float = 50
    width: float = 0
    lows: float = 0  # -8 to 8 dB: a very gentle low shelf in front of the saturation
    quality: int = 2
    strength: float = 100  # of the reduction that made the holes
    fixed: bool = False  # a frozen reduction also cuts loud notes, so it may be filled more


def shape():
    return np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW))


def frames_of(x, size, hop):
    x = np.pad(x, (size - hop, size))
    return np.lib.stride_tricks.sliding_window_view(x, size)[::hop]


def spectrum_of(x, times=1):
    """Frames x bins. With a higher rate only the usual bins are kept, which is a perfect filter."""
    size = WINDOW * times
    window = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size))
    return np.fft.rfft(frames_of(x, size, HOP * times) * window, axis=1)[:, :BINS] / times


def sound_of(spectrum, length):
    full = np.zeros((len(spectrum), WINDOW // 2 + 1), complex)
    full[:, :BINS] = spectrum
    full[:, 0] = full[:, 0].real
    parts = np.fft.irfft(full, WINDOW, axis=1) * shape() / 2  # four windows overlap: their sum is 2
    out = np.zeros(len(parts) * HOP + WINDOW)
    for i in range(4):
        part = parts[i::4].reshape(-1)
        out[i * HOP : i * HOP + len(part)] += part
    return out[WINDOW - HOP :][:length]


def spread(v, reach):
    """Average over the neighbour frequencies. reach: how many bins, for every bin."""
    keep = np.exp(-1 / reach)
    up, down = v.copy(), v.copy()
    for b in range(1, BINS):
        up[:, b] += keep[b] * up[:, b - 1]
    for b in range(BINS - 2, -1, -1):
        down[:, b] += keep[b] * down[:, b + 1]
    return up + down - v


def level_around(power, solid, reach, root):
    """The level around every frequency, between the lower and the higher side.

    solid: how much a frequency counts, so the holes do not. root: 1 is the average, which the
    loudest harmonics decide. Close to 0 is the typical level, also between the harmonics.
    """
    keep = np.exp(-1 / reach)
    low, high, low_part, high_part = power**root * solid, power**root * solid, solid.copy(), solid.copy()
    for b in range(1, BINS):
        low[:, b] += keep[b] * low[:, b - 1]
        low_part[:, b] += keep[b] * low_part[:, b - 1]
    for b in range(BINS - 2, -1, -1):
        high[:, b] += keep[b] * high[:, b + 1]
        high_part[:, b] += keep[b] * high_part[:, b + 1]
    return ((low / low_part) * (high / high_part)) ** (0.5 / root)


def soft(p):
    q = np.pad(p, ((0, 0), (1, 1)), "edge")
    return 0.25 * q[:, :-2] + 0.5 * q[:, 1:-1] + 0.25 * q[:, 2:]


def volumes(power):
    """What brings the music to the usual loudness, and if there is music. For every frame."""
    out, music, average, count = np.zeros(len(power)), np.zeros(len(power), bool), 0.0, 0
    for k, now in enumerate(power):
        music[k] = now > 1e-10 and (count == 0 or now >= 1e-3 * average)
        if music[k]:
            if count and now > 1e3 * max(average, 1e-10):
                count = 0  # everything before was only noise
            count += 1
            average += max(1 / 560, 1 / count) * (now - average)
        out[k] = LOUDNESS / np.sqrt(max(average, 1e-10))
    return out, music


def upsample(x, times):
    """Twice or four times the sample rate, with a long linear filter: flat to 20 kHz, then steep."""
    while times > 1:
        n = np.arange(-HALF, HALF + 1)
        taps = np.sinc(n / 2) * np.kaiser(2 * HALF + 1, 12)
        up = np.zeros(2 * len(x))
        up[::2] = x
        size = 2 ** int(np.ceil(np.log2(len(up) + len(taps))))
        x = np.fft.irfft(np.fft.rfft(up, size) * np.fft.rfft(taps, size), size)[HALF : HALF + len(up)]
        times //= 2
    return x


def average_curve(a, b, share):
    """The average of the saturation curve x / sqrt(1 + x^2) between two samples.

    share: the part of the time in which the value moved from a to b. Before that, it stayed at a.
    This is the exact integral (antiderivative anti-aliasing, ADAA). For this curve it needs no
    division by b - a, so it is just as exact when the two are almost the same.
    """
    ra, rb = np.sqrt(1 + a * a), np.sqrt(1 + b * b)
    return (1 - share) * a / ra + share * (a + b) / (ra + rb)


def saturate(x, rate, drive, tone, memory):
    """Tape for the highs and the transients, transformer for the lows. x has a loudness of LOUDNESS.

    The memories:
    - Magnetic hysteresis: "plays" follow the sound like a gear with some free play. So the way up
      is another one than the way down. Between two samples this has an exact integral as well.
    - Core flux: the transformer saturates by the integral of the sound, so the lows come first.
    - Bias shift: loud passages move the middle of the curve, which adds even harmonics.
    - Self-erasure: loud highs make the highs on the tape quieter for a moment.
    """
    x = x * 10 ** ((-12 + 30 * drive) / 20) / LOUDNESS
    part = int(0.2 * SR) * (rate // SR)  # all parts are calculated at once, each with some time to settle
    count = -(-len(x) // part)
    x = np.pad(x, (part, count * part - len(x)))
    rows = np.lib.stride_tricks.sliding_window_view(x, 2 * part)[::part].T  # samples x parts
    out = np.zeros((part, rows.shape[1]))

    def pole(f):
        return 1 - np.exp(-2 * np.pi * f / rate)

    radii = np.arange(PLAYS)[:, None] / (PLAYS - 1) * 0.9 * memory
    tape_low, erase_low, slow = pole(3000), pole(5000), pole(1 / (2 * np.pi * 0.03))
    detect = pole(1 / (2 * np.pi * 0.003))
    flux_low = pole(40)
    n = rows.shape[1]
    zero = np.zeros(n)
    low1, low2, low3, loud_high, level, flux = (zero.copy() for _ in range(6))
    tape_in, core_in, tape_back = zero.copy(), zero.copy(), zero.copy()
    tape_play, core_play = np.zeros((PLAYS, n)), np.zeros((PLAYS, n))
    HIGHS, FLUX = 1.8, 12.0

    def hysteresis(old, new, play):
        moved = np.clip(play, new - radii, new + radii)
        share = np.minimum(1, np.abs(moved - play) / np.maximum(np.abs(new - old), 1e-12))
        return average_curve(play, moved, share).mean(axis=0), moved

    for i in range(2 * part):
        v = rows[i]
        level += slow * (np.abs(v) - level)
        bias = 0.5 * memory * level

        # Tape: the highs are lifted before and lowered after it, like on a real machine.
        low1 += tape_low * (v - low1)
        lifted = v + HIGHS * (v - low1)
        low2 += erase_low * (lifted - low2)
        high = lifted - low2
        loud_high += detect * (np.abs(high) - loud_high)
        new = low2 + high / (1 + 1.5 * memory * loud_high) + bias
        y, tape_play = hysteresis(tape_in, new, tape_play)
        tape_in = new
        # the exact opposite of the lift: y = t + HIGHS * (t - low(t))
        t = (y + HIGHS * (1 - tape_low) * tape_back) / (1 + HIGHS * (1 - tape_low))
        tape_back = tape_back + tape_low * (t - tape_back)

        # Transformer: the flux is the integral of the voltage. After the core it is undone.
        flux = flux + flux_low * (v - flux)
        new = FLUX * flux + 0.15 * v + 0.5 * bias
        z, core_play = hysteresis(core_in, new, core_play)
        core_in = new
        core = (z - (1 - flux_low) * low3) / flux_low / (FLUX + 0.15 / flux_low)
        low3 = z

        if i >= part:
            out[i - part] = tone * t + (1 - tone) * core
    return out.T.reshape(-1)


def round_peaks(x, amount):
    """Turn down what is louder for 4 ms than in the last 30 ms, by up to 12 dB."""
    power = np.cumsum(np.pad(x**2, (AHEAD + 1, AHEAD)))
    short = np.maximum(0, power[2 * AHEAD :] - power[: -2 * AHEAD])[: len(x)] / (2 * AHEAD)
    speed = 1 - np.exp(-1 / (0.03 * SR))
    usual = np.array(list(accumulate(short.tolist(), lambda old, new: old + speed * (new - old), initial=0.0))[1:])
    return x * np.clip((usual + 1e-14) / (short + 1e-14), 1 / 16, 1) ** (amount / 2)


def fill(before, after, s=Settings(), details=None):
    length = len(before)
    amount, drive, tone, memory, smooth, width, strength = (
        v / 100 for v in (s.amount, s.drive, s.tone, s.memory, s.smooth, s.width, s.strength))
    amount *= min(1, s.drive / FADE)
    if length == 0 or strength <= 0 or drive <= 0 or not np.any(after):
        return np.zeros(length)
    old, new = spectrum_of(before), spectrum_of(after)
    count = len(new)
    hops = np.pad(after, (0, count * HOP - length)).reshape(-1, HOP)
    volume, music = volumes(np.mean(hops**2, axis=1))
    volume = volume[:, None]
    old, new = old * volume, new * volume
    power, bins = np.abs(new) ** 2, np.arange(BINS)

    # 1. The holes, with slightly soft edges.
    exact = np.maximum(0, 10 * np.log10((soft(np.abs(old) ** 2) + QUIET) / (soft(power) + QUIET)))
    depth = exact.copy()
    if width > 0:
        keep = np.exp(-1 / (width * np.maximum(3, 0.06 * bins)))
        for b in range(1, BINS):
            depth[:, b] = np.maximum(depth[:, b], keep[b] * depth[:, b - 1])
        for b in range(BINS - 2, -1, -1):
            depth[:, b] = np.maximum(depth[:, b], keep[b] * depth[:, b + 1])
    hole = 1 - 10 ** (-depth / 20)
    solid = 10 ** (-exact / 5) + 1e-6

    # 2. The copy, at the usual loudness.
    deeper = 10 ** (-np.minimum(60, exact * min(8, 2 / strength - 1)) / 20)
    shelf = 10 ** (-SHELF / 20 / (1 + (10000 / np.maximum(1, bins * SR / WINDOW)) ** 8))
    shelf = shelf * 10 ** (s.lows / 20 / (1 + bins * SR / WINDOW / LOWS))
    copy = sound_of(new * deeper * shelf, length)

    # 3. Its harmonics. The second transform comes LATE samples too late, like in the plugin.
    rich = saturate(upsample(copy, s.quality), SR * s.quality, drive, tone, memory)
    rich = spectrum_of(np.pad(rich, (LATE * s.quality, 0)), s.quality)[:count]
    rich = np.pad(rich, ((0, count - len(rich)), (0, 0)))

    # 4. How loud: like the music around the hole, without its short peaks, and never louder.
    near = np.maximum(4, 0.12 * bins)
    root = 0.5 if s.fixed else 0.1
    around = level_around(power + 1e-9, solid, near, root)
    offsets = np.arange(-BACK, LATER + 1)
    weights = np.exp(-0.5 * (offsets / (0.3 + 3 * smooth)) ** 2)
    padded = np.pad(around, ((BACK, LATER), (0, 0)), "edge")
    ceiling = sum(w * padded[BACK + o : BACK + o + count] for w, o in zip(weights / weights.sum(), offsets))
    ceiling = SAFE * np.minimum(around, ceiling)
    usual, n = np.zeros(BINS), 0
    target = np.zeros_like(ceiling)
    for k in range(count):  # when the music gets quieter than usual, the fill gets even quieter
        if music[k]:
            n += 1
            usual += max(1 / 140, 1 / n) * (ceiling[k] - usual)
        target[k] = ceiling[k] * np.minimum(1, ceiling[k] / (usual + 1e-9)) ** EXPAND
    own = spread(np.abs(rich) ** 2 * hole**2, near) / (spread(hole**2, near) + 1e-9)
    beside = level_around(np.abs(rich) ** 2 + 1e-9, solid, near, root)
    gain = np.sqrt(np.minimum(target / (own + 1e-9), 10 ** (LIFT / 10) * target / beside))
    high = np.clip(np.log2(np.maximum(1, bins * SR / WINDOW) / 200) / np.log2(40), 0, 1)  # 200 Hz to 8 kHz
    tilt = -18 * ((tone - 0.5) * (1 - high) if tone > 0.5 else (0.5 - tone) * high)
    out = rich * hole * gain * 10 ** (tilt / 20)

    # 5. What stays at the same level for seconds sounds like static again, so it is turned down.
    p = soft(np.abs(out) ** 2) + 1e-6
    mean, logs, n = np.zeros(BINS), np.zeros(BINS), 0
    for k in range(count):
        if music[k]:
            n += 1
            mean += max(1 / 100, 1 / n) * (p[k] - mean)
            logs += max(1 / 100, 1 / n) * (np.log10(p[k]) - logs)
        if n:
            moving = 10 * (np.log10(mean) - logs)  # 0 dB: always the same level
            out[k] *= 10 ** (-STEADY / 20 * np.clip(1 - moving / 6, 0, 1))
    if details is not None:
        details.update(hole=hole, around=around, volume=volume, rich=rich, out=out)
    return amount * round_peaks(sound_of(out / volume, length + LATE)[LATE:], smooth)
