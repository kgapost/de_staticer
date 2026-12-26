"""Read and write WAV files with NumPy only.

Python's own wave module cannot read the 32-bit float files many DAWs export.
"""
import struct
from pathlib import Path

import numpy as np

PCM, FLOAT, EXTENSIBLE = 1, 3, 0xFFFE


def write_wav(path, x, sr):
    """Write audio as 32-bit float: mono (samples) or several channels (samples, channels)."""
    channels = 1 if np.ndim(x) == 1 else np.shape(x)[1]
    data = np.asarray(x, dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", FLOAT, channels, sr, sr * 4 * channels, 4 * channels, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt \
        + b"data" + struct.pack("<I", len(data)) + data
    Path(path).write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def read_wav(path):
    """Return (mono audio, sample rate). Several channels are averaged."""
    x, sr = read_channels(path)
    return x.mean(axis=1), sr


def read_channels(path):
    """Return (audio as (samples, channels), sample rate)."""
    raw = Path(path).read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a WAV file")
    fmt = data = None
    pos = 12
    while pos + 8 <= len(raw):
        name, size = raw[pos : pos + 4], struct.unpack_from("<I", raw, pos + 4)[0]
        chunk = raw[pos + 8 : pos + 8 + size]
        if name == b"fmt ":
            fmt = chunk
        elif name == b"data":
            data = chunk
        pos += 8 + size + size % 2
    if fmt is None or data is None:
        raise ValueError(f"{path}: missing audio data")

    kind, channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", fmt)
    if kind == EXTENSIBLE:
        kind = struct.unpack_from("<H", fmt, 24)[0]
    data = data[: len(data) // (channels * bits // 8) * (channels * bits // 8)]
    if kind == FLOAT and bits in (32, 64):
        x = np.frombuffer(data, dtype=f"<f{bits // 8}").astype(float)
    elif kind == PCM and bits in (16, 32):
        x = np.frombuffer(data, dtype=f"<i{bits // 8}") / 2.0 ** (bits - 1)
    elif kind == PCM and bits == 24:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((len(b), 4), dtype=np.uint8)
        padded[:, 1:] = b
        x = padded.view("<i4")[:, 0] / 2.0**31
    else:
        raise ValueError(f"{path}: unsupported WAV format ({kind}, {bits} bit)")
    return x.reshape(-1, channels), sr
