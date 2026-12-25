"""EEMD method: split the audio into layers, find the layer with the static part, and
either remove that layer or make it less static with wow and flutter.

EMD takes the fastest wiggles out of the signal first, then slower and slower ones.
EEMD repeats this with a little added noise and averages the results. Here every noise
is used twice, once upside down, so it cancels out and the layers add up to the input.
"""
import numpy as np

LAYERS = 8
SIFTS = 8  # rounds of cleaning per layer
TRIALS = 16  # EMD runs that are averaged
NOISE = 0.2  # added noise compared with the loudness of the audio
STANDS_OUT_DB = 10.0  # a still peak must rise this far above its neighbours
WINDOW, HOP = 4096, 1024


def smooth_line(positions, values, length):
    """A smooth curve through the points (cubic, with slopes taken from the neighbours)."""
    positions = np.concatenate([[-1 - positions[0]], positions, [2 * length - positions[-1]]]).astype(float)
    values = np.concatenate([[values[0]], values, [values[-1]]])
    slope = np.gradient(values, positions)
    i = np.repeat(np.arange(len(positions) - 1),
                  np.diff(np.clip(np.ceil(positions), 0, length)).astype(int))
    width = np.diff(positions)[i]
    t = (np.arange(length) - positions[i]) / width
    a, b = values[i], values[i + 1]
    return (a * (1 + 2 * t) * (1 - t) ** 2 + b * t**2 * (3 - 2 * t)
            + width * (slope[i] * t * (1 - t) ** 2 - slope[i + 1] * t**2 * (1 - t)))


def emd(x):
    """Layers from fast to slow. The last one is what is left. They add up to x."""
    layers = np.zeros((LAYERS + 1, len(x)))
    rest = x.copy()
    for k in range(LAYERS):
        layer = rest.copy()
        for _ in range(SIFTS):
            rising = np.diff(layer) > 0
            turns = rising[:-1] != rising[1:]
            tops = np.flatnonzero(turns & rising[:-1]) + 1
            bottoms = np.flatnonzero(turns & ~rising[:-1]) + 1
            if len(tops) < 4 or len(bottoms) < 4:
                break
            layer -= (smooth_line(tops, layer[tops], len(x))
                      + smooth_line(bottoms, layer[bottoms], len(x))) / 2
        layers[k] = layer
        rest -= layer
    layers[LAYERS] = rest
    return layers


def eemd(x, seed=0):
    rng = np.random.default_rng(seed)
    total = np.zeros((LAYERS + 1, len(x)))
    for _ in range(TRIALS // 2):
        noise = NOISE * np.std(x) * rng.standard_normal(len(x))
        total += emd(x + noise) + emd(x - noise)
    return total / (2 * (TRIALS // 2))


def stillness(layer):
    """How far the most constant frequency of a layer rises above its neighbours, in dB."""
    frames = np.lib.stride_tricks.sliding_window_view(layer, WINDOW)[::HOP]
    level = 20 * np.log10(np.abs(np.fft.rfft(frames * np.hanning(WINDOW), axis=1)) + 1e-9)
    always = np.percentile(level, 10, axis=0)
    usual = np.median(level, axis=0)
    best = 0.0
    for i in np.flatnonzero(usual > usual.max() - 30):  # only where this layer has its sound
        if i > 8 and always[i] == always[i - 3 : i + 4].max():
            best = max(best, always[i] - np.median(always[max(0, i - 24) : i + 25]))
    return best


def wow_and_flutter(x, sr):
    """Slow and fast changes of speed, as on an old tape machine."""
    t = np.arange(len(x)) / sr
    late = 0.002 * np.sin(2 * np.pi * 0.8 * t) + 0.0001 * np.sin(2 * np.pi * 7 * t + 1)
    return np.interp(t + late, t, x)


def clean_both(x, sr):
    """Return (audio without the still layer, audio with a wobbling still layer, found)."""
    if len(x) < 2 * WINDOW or not np.any(x):
        return x, x, []
    layers = eemd(x)
    scores = [stillness(layer) for layer in layers]
    k = int(np.argmax(scores))
    if scores[k] < STANDS_OUT_DB:
        return x, x, []
    without = x - layers[k]
    return without, without + wow_and_flutter(layers[k], sr), [k]


def clean_up(x, sr, wobble=False):
    removed, wobbled, found = clean_both(x, sr)
    return (wobbled if wobble else removed), [{"type": "layer", "freq": k} for k in found]
