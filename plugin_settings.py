"""Read a frozen reduction from the saved state of the plugin.

A DAW wraps the state in its own data. So we look for the mark that getStateInformation() in
plugin/Plugin.cpp writes at the start. After it comes a 1 if Freeze is on, and then 2 x 848 volumes
between 0.001 and 1.
"""
import base64
import binascii
from pathlib import Path

import numpy as np

FROZEN = b"DSt2\x01"  # the mark, and Freeze is on
BINS = 848
CURVE = 1 + 4 * BINS  # is it frozen, and the volume of every frequency


def frozen_reduction(path):
    """Return the frozen reduction of every channel in dB. The file has the state, also as base64."""
    raw = Path(path).read_bytes()
    try:
        raw = base64.b64decode(b"".join(raw.split()), validate=True)
    except binascii.Error:
        pass  # not base64
    start = raw.find(FROZEN)
    while 0 <= start <= len(raw) - len(FROZEN) - 2 * CURVE:
        curves = []
        for c in range(2):
            place = start + len(FROZEN) + c * CURVE
            gains = np.frombuffer(raw, "<f4", BINS, place + 1).astype(float)
            if raw[place] == 1 and np.all((gains >= 0.000999) & (gains <= 1)):
                curves.append(-20 * np.log10(gains))
        if curves:
            return curves
        start = raw.find(FROZEN, start + 1)
    raise ValueError(f"{path}: no frozen reduction found. Is Freeze on, and has the plugin heard some music?")
