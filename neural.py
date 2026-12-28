"""Two neural networks that remove static problems.

Both look at the sound in short blocks (43 ms) and only use the past, so they could run
live. They work up to 20 kHz (the simple one up to 9 kHz). Higher sound passes unchanged.

    simple     A few small filters. For each block and frequency it chooses a volume
               between 0 and 1. It sees 0.15 s of the past, plus a slow average.
    elaborate  Has a memory for every frequency, so it can learn what "always there"
               means. It can turn a frequency down and also subtract a tone from it.
    live       The elaborate network, trained for the plugin: long audio, music that
               changes, and a volume that follows the loudness.
    gentle     The elaborate network, trained to protect the music. It leaves more static.
    gentle_live  The gentle network, trained for the plugin.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

SR = 48000
WINDOW, HOP = 2048, 1024
BINS = 848  # 19.9 kHz
SIMPLE_BINS = 384  # 9 kHz, for the simple network
SLOW = 0.98  # the slow average remembers about a second
MODELS = Path(__file__).parent / "models"


def to_spectrum(x):
    """(batch, samples) -> (batch, time, frequency), complex."""
    x = nn.functional.pad(x, (WINDOW - HOP, WINDOW))
    window = torch.hann_window(WINDOW, dtype=x.dtype, device=x.device) ** 0.5
    return torch.fft.rfft(x.unfold(-1, WINDOW, HOP) * window)


def to_audio(spectrum, length):
    window = torch.hann_window(WINDOW, dtype=spectrum.real.dtype, device=spectrum.device) ** 0.5
    frames = torch.fft.irfft(spectrum, WINDOW) * window  # overlapping windows add up to 1
    size = (frames.shape[1] - 1) * HOP + WINDOW
    x = nn.functional.fold(frames.transpose(1, 2), (1, size), (1, WINDOW), stride=(1, HOP))
    return x[:, 0, 0, WINDOW - HOP : WINDOW - HOP + length]


def slow_average(level):
    """Average of the past for every frequency. It starts at the first block."""
    if level.is_cuda and level.shape[1] <= 3000:  # the same in one step, much faster there
        t = torch.arange(level.shape[1], device=level.device, dtype=torch.float64)
        weight = torch.clamp(1 / (t + 1), min=1 - SLOW)
        kept = torch.cumsum(torch.log1p(-weight[1:]), 0)
        kept = torch.cat([torch.zeros_like(t[:1]), kept])
        table = torch.tril(weight * torch.exp(kept[:, None] - kept))
        return torch.einsum("ts,bsf->btf", table.to(level.dtype), level)
    out, state = [], level[:, 0]
    weight = 1.0
    for t in range(level.shape[1]):
        weight = max(1 - SLOW, 1 / (t + 1))
        state = state + weight * (level[:, t] - state)
        out.append(state)
    return torch.stack(out, 1)


def weaken(before, after, strength):
    """Scale every change from one spectrum to another in dB (0 = nothing, 1 = all of it)."""
    ratio = (after.abs() + 1e-9) / (before.abs() + 1e-9)
    turn = torch.angle(after * before.conj())
    return before * torch.polar(ratio**strength, strength * turn)


def follow_loudness(x):
    """The volume of every block when the loudness is only known up to now.

    The plugin does the same (updateVolume in plugin/Cleaner.cpp). x is (batch, samples).
    """
    blocks = nn.functional.pad(x, (WINDOW - HOP, WINDOW)).unfold(-1, WINDOW, HOP)[..., HOP:]
    volumes = []
    for powers in torch.mean(blocks.double() ** 2, -1).tolist():
        power, count, row = 0.0, 0, []
        for now in powers:
            if count == 0 or now > 1e-3 * power:  # a pause does not change the volume
                count += 1
                power += max(1 / 280, 1 / count) * (now - power)
            row.append(0.1 / max(power, 1e-10) ** 0.5)
        volumes.append(row)
    return torch.tensor(volumes, dtype=torch.float32, device=x.device)


def look(spectrum, volume=None, bins=BINS):
    """What the networks see. Returns (features, steady spectrum, slow average level).

    If the volume changes from block to block, the slow average moves along with it.
    """
    s = spectrum[..., :bins]
    level = torch.log(s.abs() + 1e-5)
    change = 0 if volume is None else torch.log(volume)[..., None]
    slow = slow_average(level - change) + change
    around = nn.functional.avg_pool1d(slow, 25, 1, 12, count_include_pad=False)
    # Turn every frequency back by its own speed: a constant tone then nearly stands still.
    t = torch.arange(s.shape[1], device=s.device)[:, None]
    number = torch.arange(bins, device=s.device)
    turn = torch.exp(-2j * torch.pi * ((t * number * HOP) % WINDOW) / WINDOW)
    steady = s * turn
    shape = steady / torch.exp(slow)  # compared with its usual level
    shape = shape / (1 + shape.abs())
    features = torch.stack([level / 4, level - slow, slow - around, shape.real, shape.imag], 1)
    return features, steady, slow, turn


class Simple(nn.Module):
    def __init__(self, size=24):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Conv2d(3, size, (3, 7), padding=(0, 3)), nn.Conv2d(size, size, (3, 7), padding=(0, 3)),
             nn.Conv2d(size, size, (3, 7), padding=(0, 3))])
        self.out = nn.Conv2d(size, 1, 1)
        nn.init.constant_(self.out.bias, 3.0)  # start by changing almost nothing

    def forward(self, spectrum):
        features, _, _, _ = look(spectrum, bins=SIMPLE_BINS)
        h = features[:, :3]
        for layer in self.layers:
            h = torch.relu(layer(nn.functional.pad(h, (0, 0, 2, 0))))  # only the past
        volume = torch.sigmoid(self.out(h))[:, 0]
        return torch.cat([spectrum[..., :SIMPLE_BINS] * volume, spectrum[..., SIMPLE_BINS:]], -1)


class Elaborate(nn.Module):
    def __init__(self, size=24, memory=32):
        super().__init__()
        self.before = nn.Sequential(nn.Conv1d(5, size, 9, padding=4), nn.ReLU(),
                                    nn.Conv1d(size, size, 5, padding=2), nn.ReLU())
        self.memory1 = nn.GRU(size, memory, batch_first=True)
        self.between = nn.Sequential(nn.Conv1d(memory + size, size, 7, padding=3), nn.ReLU())
        self.memory2 = nn.GRU(size, memory, batch_first=True)
        self.out = nn.Conv1d(memory + size, 4, 5, padding=2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)  # start by changing nothing

    def forward(self, spectrum, volume=None):
        features, steady, slow, turn = look(spectrum, volume)
        batch, channels, time, bins = features.shape

        def per_moment(module, h):  # look across frequencies
            return module(h.transpose(1, 2).reshape(batch * time, -1, bins)) \
                .reshape(batch, time, -1, bins).transpose(1, 2)

        def remember(module, h):  # every frequency has its own memory
            h, _ = module(h.permute(0, 3, 2, 1).reshape(batch * bins, time, -1))
            return h.reshape(batch, bins, time, -1).permute(0, 3, 2, 1)

        a = per_moment(self.before, features)
        b = remember(self.memory1, a)
        c = per_moment(self.between, torch.cat([a, b], 1))
        d = remember(self.memory2, c)
        out = per_moment(self.out, torch.cat([c, d], 1))
        volume = torch.complex(1 + out[:, 0], out[:, 1])
        tone = torch.complex(out[:, 2], out[:, 3]) * torch.exp(slow)
        cleaned = (steady * volume - tone) * turn.conj()
        return torch.cat([cleaned, spectrum[..., BINS:]], -1)


KINDS = {"simple": Simple, "elaborate": Elaborate, "live": Elaborate, "gentle": Elaborate, "gentle_live": Elaborate}
LIVE_KINDS = ("live", "gentle_live")  # these follow the loudness, like the plugin


def load(kind):
    model = KINDS[kind]()
    model.load_state_dict(torch.load(MODELS / f"{kind}.pt", weights_only=True, map_location="cpu"))
    return model.eval()


def clean_up(x, sr, model):
    if sr != SR:
        raise ValueError(f"The networks were trained at {SR} Hz, not {sr} Hz")
    if len(x) == 0 or not np.any(x):
        return x
    volume = 0.1 / np.sqrt(np.mean(x**2))  # the same loudness as in training
    with torch.inference_mode():
        wave = torch.from_numpy(np.asarray(x * volume, dtype=np.float32))[None]
        y = to_audio(model(to_spectrum(wave)), len(x))
    return y[0].numpy().astype(float) / volume
