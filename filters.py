"""The peaking EQ shared by the test audio (to boost) and the removal method (to cut)."""
import numpy as np


def peak_response(freqs, sr, freq, gain_db, q):
    """Frequency response of a standard peaking EQ. Negative gain is its exact inverse."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * q)
    z = np.exp(-2j * np.pi * freqs / sr)
    top = (1 + alpha * a) - 2 * np.cos(w0) * z + (1 - alpha * a) * z**2
    bottom = (1 + alpha / a) - 2 * np.cos(w0) * z + (1 - alpha / a) * z**2
    return top / bottom


def apply_resonances(x, resonances, sr=48000, invert=False):
    """Boost (or with invert, cut) each {"freq", "gain_db", "q"}."""
    size = len(x) + sr  # one second of room for the filters to ring out
    freqs = np.fft.rfftfreq(size, 1 / sr)
    spectrum = np.fft.rfft(x, size)
    for r in resonances:
        gain = -r["gain_db"] if invert else r["gain_db"]
        spectrum *= peak_response(freqs, sr, r["freq"], gain, r["q"])
    return np.fft.irfft(spectrum, size)[: len(x)]
