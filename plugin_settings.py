"""Read a frozen reduction, and what the fill knew about the music, from the saved state of the plugin.

A DAW wraps the state in its own data. So we look for the mark that getStateInformation() in
plugin/Plugin.cpp writes at the start. After it comes a 1 if Freeze is on, and then for both channels
848 volumes between 0.001 and 1. Behind them, also for both channels, is what the fill has learnt.
"""
import base64
import binascii
from pathlib import Path

import numpy as np

import fill

FROZEN = b"DSt3\x01"  # the mark, and Freeze is on
BINS = 848
CURVE = 1 + 4 * BINS  # is it frozen, and the volume of every frequency
MEMORY = 1 + 4 + 3 * 4 * BINS  # is it there, the loudness, the usual level, standing tones, and the loudness for the auto gain


def frozen_reduction(path):
    """Return (the frozen reduction in dB, the fill.Memory or None) of every channel. The file has the state, also as base64."""
    raw = Path(path).read_bytes()
    try:
        raw = base64.b64decode(b"".join(raw.split()), validate=True)
    except binascii.Error:
        pass  # not base64
    start = raw.find(FROZEN)
    while 0 <= start <= len(raw) - len(FROZEN) - 2 * (CURVE + MEMORY):
        curves = []
        for c in range(2):
            place = start + len(FROZEN) + c * CURVE
            gains = np.frombuffer(raw, "<f4", BINS, place + 1).astype(float)
            if raw[place] == 1 and np.all((gains >= 0.000999) & (gains <= 1)):
                known = start + len(FROZEN) + 2 * CURVE + c * MEMORY
                values = np.frombuffer(raw, "<f4", 1 + 2 * BINS, known + 1).astype(float)
                memory = fill.Memory(values[0], values[1 : 1 + BINS], values[1 + BINS :]) if raw[known] == 1 else None
                curves.append((-20 * np.log10(gains), memory))
        if curves:
            return curves
        start = raw.find(FROZEN, start + 1)
    raise ValueError(f"{path}: no frozen reduction found. Is Freeze on, and has the plugin heard some music?")
