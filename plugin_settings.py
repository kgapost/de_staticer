"""Read a frozen reduction from the saved state of the plugin.

A DAW wraps the state in its own data. So we look for the bytes that getStateInformation() in
plugin/Plugin.cpp writes when Freeze is on. They are easy to recognise: 10 settings that must be
in their range, and then 2 x 848 volumes between 0.001 and 1.
"""
import base64
import binascii
import struct
from pathlib import Path

import numpy as np

SETTINGS = struct.Struct("<?ffbffff?")  # bypass, mix, strength, mode, pause, low, high, attack, freeze
BINS = 848
CURVE = 1 + 4 * BINS  # is it frozen, and the volume of every frequency


def frozen_reduction(path):
    """Return the frozen reduction of every channel in dB. The file has the state, also as base64."""
    raw = Path(path).read_bytes()
    try:
        raw = base64.b64decode(b"".join(raw.split()), validate=True)
    except binascii.Error:
        pass  # not base64
    size = SETTINGS.size + 2 * CURVE
    for start in range(len(raw) - size + 1):
        if raw[start] > 1 or raw[start + SETTINGS.size - 1] != 1:
            continue
        _, mix, strength, mode, pause, low, high, attack, _ = SETTINGS.unpack_from(raw, start)
        if not (0 <= mix <= 100 and 0 <= strength <= 100 and mode in (0, 1, 2) and -60 <= pause <= -10
                and 30 <= low <= 20000 and 30 <= high <= 20000 and 0 <= attack <= 50):
            continue
        curves = []
        for c in range(2):
            place = start + SETTINGS.size + c * CURVE
            gains = np.frombuffer(raw, "<f4", BINS, place + 1).astype(float)
            if raw[place] == 1 and np.all((gains >= 0.000999) & (gains <= 1)):
                curves.append(-20 * np.log10(gains))
        if curves:
            return curves
    raise ValueError(f"{path}: no frozen reduction found. Is Freeze on, and has the plugin heard some music?")
