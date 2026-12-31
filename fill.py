"""Fill the holes that the reduction made with harmonics of the music itself.

    fill(before, after, Settings(...)) returns only the sound that belongs into the holes.
    Add it to "after". Both are one channel at 48 kHz.

1. The holes: where, when and how much "after" is quieter than "before".
2. A copy of the cleaned sound gets much deeper holes, so no static is left in it, and less above
   10 kHz (this is never undone: the air comes from the harmonics of lower notes). "lows" makes its
   lows louder or quieter. This needs no opposite later, because step 4 decides how loud the fill is.
3. The copy is saturated by a tape and a transformer, see saturate().
4. Only what falls into the holes is kept. It follows the loudness of the music around the hole and
   stays below it, up to 100 % drive. Above that it gets louder, until it is heard over the music.
   Short peaks and standing tones are turned down.
5. "movement" makes it live, like a real machine that is never quite the same, see Movement.

With "whole" it returns the whole sound before the reduction, saturated and as loud as it was.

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
DENSER, LOUDER = 12.0, 24.0  # dB: what 200 % drive adds to 100 %, before and after the saturation
LOWS = 300  # Hz: where the low shelf in front of the saturation does half of its gain
LIFT = 6.0  # dB: how much louder than next to the hole the harmonics may be made
SAFE = 0.8  # up to 100 % drive the fill stays 1 dB below the music around the hole
EXPAND = 0.35  # how much more the fill moves than the music
STEADY = 12.0  # dB: how much a standing tone is turned down
DELAY = 2 * WINDOW - HOP + LATE + AHEAD  # of the plugin
TAPS = 32  # for reading between two samples


@dataclass
class Settings:
    """All in percent except lows (dB) and quality, which is 1, 2 or 4 times the sample rate. Drive goes up to 200."""
    amount: float = 100
    drive: float = 50
    tone: float = 50
    memory: float = 50
    smooth: float = 50
    width: float = 0
    lows: float = 0  # -8 to 8 dB: a very gentle low shelf in front of the saturation
    quality: int = 2
    amounts: object = 1  # how strong the reduction is that made the holes, for all or every frequency, see amounts() in clean.py
    curve: object = None  # a frozen reduction: how loud every frequency still is, 0 to 1
    memory_of: object = None  # a Memory from the plugin. Without it, a frozen reduction gets one from the whole sound
    whole: bool = False
    movement: float = 0  # up to 200
    channel: int = 0  # 0 is left, 1 is right: they move differently


@dataclass
class Memory:
    """What the fill has learnt about the music. Freeze keeps it, so the fill does not change any more."""
    loudness: float  # the average power of the music
    usual: object  # the usual level around every frequency
    steady: object  # what standing tones get, in dB


def ear(bins):
    """How much louder a frequency counts for the ear, about like in LUFS. The same as earWeight() in plugin/Reduction.h."""
    f = np.arange(bins) * SR / WINDOW
    low, high = f**2 / (f**2 + 38**2), (f / 1500) ** 4
    return low**2 * (1 + 2.5 * high) / (1 + high)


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


def level_around(power, solid, reach, root=0.1):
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


def chance(place, seed):
    """A random number from -1 to 1 for every whole number. Always the same one, also in C++."""
    h = (np.asarray(place, np.int64) & 0xFFFFFFFF).astype(np.uint32) * np.uint32(0x9E3779B1) ^ np.uint32(seed * 0x85EBCA6B & 0xFFFFFFFF)
    h = (h ^ h >> np.uint32(15)) * np.uint32(0x2C1B3C6D)
    h = (h ^ h >> np.uint32(12)) * np.uint32(0x297A2D39)
    return (h ^ h >> np.uint32(15)) / 2.0**31 - 1


def wander(x, seed):
    """A smooth random walk between -1 and 1 that gets a new direction at every whole x, and faster small ones on top."""
    def smooth(x, seed):
        n = np.floor(x)
        part = x - n
        a, b = chance(n, seed), chance(n + 1, seed)
        return a + (b - a) * part * part * (3 - 2 * part)
    x = np.atleast_1d(np.asarray(x, float))
    return (smooth(x, seed) + 0.5 * smooth(2.7 * x, seed + 100)) / 1.5


class Movement:
    """What is never quite the same in a real machine. 100 % is subtle, 200 % is far too much.

    1. Flutter: the tape does not run evenly. Most of it is the same for left and right, but a small part
       is not. This turns the highs against each other, and hardly the lows.
    2. The highs breathe: the tape does not always touch the head equally well.
    3. Grain: noise in the holes that follows the envelope of the music, so there is none without music.
    4. The bias drifts, so the harmonics slowly change their colour.
    5. Left and right are not built exactly alike: drive, bias and highs differ a bit.

    All of it depends only on the time, so the same place in the song always sounds the same.
    Every size is given for 100 % and 200 %. The largest possible values are meant, usual is a third.
    """
    def __init__(self, amount, channel):
        self.amount, self.channel = amount, channel
        self.side = -1 if channel else 1

    def size(self, normal, most):
        return normal * self.amount if self.amount <= 1 else normal * (most / normal) ** (self.amount - 1)

    def delay(self, t):
        """How much later the fill comes, in samples. It may be up to 80 samples earlier. t is in seconds."""
        wow, flutter, own = (SR / 1000 * self.size(*ms) for ms in ((0.15, 6), (0.02, 2), (0.06, 1)))
        return (max(0, wow + flutter + own - (AHEAD - TAPS // 2)) + wow * wander(0.7 * t, 1) + flutter * wander(6 * t, 2)
                + own * wander(1.5 * t, 10 + self.channel))

    def breath(self, t, high):
        """In dB, times x frequencies. high: 0 at 200 Hz, 1 at 8 kHz. Three areas move on their own."""
        low, middle, top = (wander(1.7 * t, 20 + 2 * i + self.channel)[:, None] for i in range(3))
        place = 2 * high
        move = low * np.maximum(0, 1 - place) + middle * (1 - np.abs(place - 1)) + top * np.maximum(0, place - 1)
        most = self.size(4, 18) * (0.25 + 0.75 * high)
        # the last part keeps the average loudness
        return most * move + self.side * self.size(0.5, 3) * high - 0.0158 * most**2

    def bias(self, t):
        return self.size(0.4, 2) * wander(0.35 * t, 30 + self.channel) + self.side * self.size(0.05, 0.3)

    def trim(self):
        return 10 ** (self.side * self.size(0.7, 4) / 20)

    def grain(self, count, high):
        """Random numbers for every time and frequency, with more in the highs."""
        place = np.arange(count)[:, None] * 2 * BINS + 2 * np.arange(BINS)
        noise = chance(place, 40 + self.channel) + 1j * chance(place + 1, 40 + self.channel)
        # sqrt(1.5) makes the numbers 1 on average. 2: random windows do not add up like those of a sound.
        return self.size(0.045, 0.8) * 10 ** (-6 * (1 - high) / 20) * np.sqrt(1.5) * 2 * noise


def envelope(x):
    """The loudness of the music at every moment. It rises within 1 ms and falls within 20 ms."""
    up, down = (1 - np.exp(-1 / (t * SR)) for t in (0.001, 0.02))
    follow = lambda old, new: old + (up if new > old else down) * (new - old)
    return np.sqrt(np.array(list(accumulate((x**2).tolist(), follow, initial=0.0))[1:]))


def read_between(x, places):
    """The sound at places between the samples, with a long filter that is flat to 20 kHz."""
    whole = np.floor(places).astype(np.int64)
    part = places - whole
    padded = np.pad(x, (1, 1))
    out = np.zeros(len(places))
    for tap in range(1 - TAPS // 2, TAPS // 2 + 1):
        r = np.clip((tap - part) / (TAPS // 2), -1, 1)
        out += padded[np.clip(whole + tap + 1, 0, len(x) + 1)] * np.sinc(tap - part) * np.i0(8 * np.sqrt(1 - r * r))
    return out / np.i0(8)


def saturate(x, rate, drive, tone, memory, shift=None, trim=1):
    """Tape for the highs and the transients, transformer for the lows. x has a loudness of LOUDNESS.

    The memories:
    - Magnetic hysteresis: "plays" follow the sound like a gear with some free play. So the way up
      is another one than the way down. Between two samples this has an exact integral as well.
    - Core flux: the transformer saturates by the integral of the sound, so the lows come first.
    - Bias shift: loud passages move the middle of the curve, which adds even harmonics.
    - Self-erasure: loud highs make the highs on the tape quieter for a moment.
    shift moves the bias further, for every sample of x. trim changes the drive.
    """
    x = x * 10 ** ((-12 + 30 * min(drive, 1) + DENSER * max(drive - 1, 0)) / 20) / LOUDNESS * trim
    part = int(0.2 * SR) * (rate // SR)  # all parts are calculated at once, each with some time to settle
    count = -(-len(x) // part)
    def cut(x):
        return np.lib.stride_tricks.sliding_window_view(np.pad(x, (part, count * part - len(x))), 2 * part)[::part].T

    rows = cut(x)  # samples x parts
    shifts = np.zeros((2 * part, 1)) if shift is None else cut(shift)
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
        bias = (0.5 * memory + shifts[i]) * level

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
    """How much to turn down what is louder for 4 ms than in the last 30 ms, by up to 12 dB."""
    power = np.cumsum(np.pad(x**2, (AHEAD + 1, AHEAD)))
    short = np.maximum(0, power[2 * AHEAD :] - power[: -2 * AHEAD])[: len(x)] / (2 * AHEAD)
    speed = 1 - np.exp(-1 / (0.03 * SR))
    usual = np.array(list(accumulate(short.tolist(), lambda old, new: old + speed * (new - old), initial=0.0))[1:])
    return np.clip((usual + 1e-14) / (short + 1e-14), 1 / 16, 1) ** (amount / 2)


def harmonics(copy, s, count):
    """Saturate the copy. Returns its frequencies and the movement. The second transform comes LATE samples too late, like in the plugin."""
    length = len(copy)
    move, shift, trim = Movement(s.movement / 100, s.channel) if s.movement > 0 else None, None, 1
    if move:
        grid = np.arange(count + 1)
        shift = np.interp(np.arange(length * s.quality) / (HOP * s.quality), grid, move.bias(grid * HOP / SR))
        trim = move.trim()
    rich = saturate(upsample(copy, s.quality), SR * s.quality, s.drive / 100, s.tone / 100, s.memory / 100, shift, trim)
    rich = spectrum_of(np.pad(rich, (LATE * s.quality, 0)), s.quality)[:count]
    return np.pad(rich, ((0, count - len(rich)), (0, 0))), move


def finish(out, move, high, colour, loud, length, smooth, details):
    """Back to sound. The grain gets its loudness from the sound "loud" at every moment, and its colour from the frequencies."""
    if not move:
        x = sound_of(out, length + LATE)[LATE:]
        return x * round_peaks(x, smooth)
    count = len(out)
    x = sound_of(out * 10 ** (move.breath(np.arange(count) * HOP / SR, high) / 20), length + LATE)[LATE:]
    grain = sound_of(move.grain(count, high) * colour * WINDOW / 2, length + LATE)[LATE:] * envelope(loud)
    if details is not None:
        details.update(grain=grain, still=x)
    x = x + grain
    grid = np.arange(count + 2) * HOP - DELAY % HOP
    places = np.arange(length) - np.interp(np.arange(length), grid, move.delay(grid / SR))
    return read_between(x, places) * round_peaks(x, smooth)


def fill(before, after, s=Settings(), details=None):
    length, bins = len(before), np.arange(BINS)
    amount, drive, tone, smooth, width = (v / 100 for v in (s.amount, s.drive, s.tone, s.smooth, s.width))
    amount *= min(1, s.drive / FADE) * 10 ** (LOUDER * max(drive - 1, 0) / 20)
    if length == 0 or not np.any(after) or not (s.whole or drive > 0):
        return np.zeros(length)
    old, new = spectrum_of(before), spectrum_of(after)
    count = len(new)
    hops = np.pad(before if s.whole else after, (0, count * HOP - length)).reshape(-1, HOP)
    hops = np.mean(hops**2, axis=1)
    volume, music = volumes(hops)
    fixed, memory = s.curve is not None, s.memory_of
    if fixed and not s.whole:
        volume[:] = LOUDNESS / np.sqrt(max(1e-10, memory.loudness if memory else np.mean(hops[music])))
    volume = volume[:, None]
    old, new = old * volume, new * volume
    high = np.clip(np.log2(np.maximum(1, bins * SR / WINDOW) / 200) / np.log2(40), 0, 1)  # 200 Hz to 8 kHz
    near = np.maximum(4, 0.12 * bins)
    lows = 10 ** (s.lows / 20 / (1 + bins * SR / WINDOW / LOWS))
    if s.whole:
        rich, move = harmonics(sound_of(old * lows, length), s, count)
        rich = rich / lows
        power = np.abs(old) ** 2
        loud, louder, n, match = 0.0, 0.0, 0, np.ones(count)
        for k, (a, b) in enumerate(zip(power @ ear(BINS), np.abs(rich) ** 2 @ ear(BINS))):
            if music[k]:
                n += 1
                loud += max(1 / 280, 1 / n) * (a - loud)
                louder += max(1 / 280, 1 / n) * (b - louder)
            if louder > 0:
                match[k] = np.sqrt(loud / louder)
        colour = np.sqrt(level_around(power + 1e-9, np.ones_like(power), near) / (power.sum(axis=1)[:, None] + 0.01)) if move else None
        return finish(rich * match[:, None] / volume, move, high, colour, before, length, 0, details)
    power = np.abs(new) ** 2

    # 1. The holes, with slightly soft edges. A frozen reduction makes the same holes all the time.
    exact = np.maximum(0, 10 * np.log10((soft(np.abs(old) ** 2) + QUIET) / (soft(power) + QUIET)))
    if fixed:
        exact = np.tile(-20 * np.log10(np.maximum(1e-6, np.asarray(s.curve)[:BINS])), (count, 1))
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
    amounts = np.broadcast_to(np.asarray(s.amounts, float), BINS) if np.ndim(s.amounts) == 0 else np.asarray(s.amounts)[:BINS]
    deeper = 10 ** (-np.minimum(60, exact * np.clip(2 / np.maximum(0.01, amounts) - 1, 0, 8)) / 20)
    shelf = 10 ** (-SHELF / 20 / (1 + (10000 / np.maximum(1, bins * SR / WINDOW)) ** 8))

    # 3. Its harmonics.
    rich, move = harmonics(sound_of(new * deeper * shelf * lows, length), s, count)

    # 4. How loud: like the music around the hole, without its short peaks. More drive is added at the end.
    around = level_around(power + 1e-9, solid, near)
    offsets = np.arange(-BACK, LATER + 1)
    weights = np.exp(-0.5 * (offsets / (0.3 + 3 * smooth)) ** 2)
    padded = np.pad(around, ((BACK, LATER), (0, 0)), "edge")
    ceiling = sum(w * padded[BACK + o : BACK + o + count] for w, o in zip(weights / weights.sum(), offsets))
    ceiling = SAFE * np.minimum(around, ceiling)
    usual = np.zeros_like(ceiling)
    if fixed:
        usual[:] = memory.usual if memory else ceiling[music].mean(axis=0)
    else:
        last, n = np.zeros(BINS), 0
        for k in range(count):
            if music[k]:
                n += 1
                last = last + max(1 / 140, 1 / n) * (ceiling[k] - last)
            usual[k] = last
    target = ceiling * np.minimum(1, ceiling / (usual + 1e-9)) ** EXPAND  # when the music gets quieter than usual, the fill gets even quieter
    own = spread(np.abs(rich) ** 2 * hole**2, near) / (spread(hole**2, near) + 1e-9)
    beside = level_around(np.abs(rich) ** 2 + 1e-9, solid, near)
    gain = np.sqrt(np.minimum(target / (own + 1e-9), 10 ** (LIFT / 10) * target / beside))
    tilt = -18 * ((tone - 0.5) * (1 - high) if tone > 0.5 else (0.5 - tone) * high)
    out = rich * hole * gain * 10 ** (tilt / 20)

    # 5. What stays at the same level for seconds sounds like static again, so it is turned down.
    def standing(mean, logs):  # in dB
        return -STEADY * np.clip(1 - 10 * (np.log10(mean) - logs) / 6, 0, 1)

    p = soft(np.abs(out) ** 2) + 1e-6
    if fixed:
        steady = memory.steady if memory else standing(p[music].mean(axis=0), np.log10(p[music]).mean(axis=0))
        out = out * 10 ** (np.asarray(steady) / 20)
        if details is not None:
            details.update(memory=Memory((LOUDNESS / volume[0, 0]) ** 2, usual[0], steady))
    else:
        mean, logs, n = np.zeros(BINS), np.zeros(BINS), 0
        for k in range(count):
            if music[k]:
                n += 1
                mean += max(1 / 100, 1 / n) * (p[k] - mean)
                logs += max(1 / 100, 1 / n) * (np.log10(p[k]) - logs)
            if n:
                out[k] *= 10 ** (standing(mean, logs) / 20)
    if details is not None:
        details.update(hole=hole, around=around, volume=volume, rich=rich, out=out)

    # 6. The movement.
    colour = hole * np.sqrt(target / (power.sum(axis=1)[:, None] + 0.01))
    return amount * finish(out / volume, move, high, colour, after, length, smooth, details)
