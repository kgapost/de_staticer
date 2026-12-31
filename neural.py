"""The neural networks that remove static problems.

They look at the sound in short blocks (43 ms) and only use the past, so they could run
live. They work up to 20 kHz. Higher sound passes unchanged. All have the same structure
and differ only in their training.

    elaborate  Has a memory for every frequency, so it can learn what "always there"
               means. It can turn a frequency down and also subtract a tone from it.
    live       The elaborate network, trained for the plugin: long audio, music that
               changes, and a volume that follows the loudness.
    gentle     The elaborate network, trained to protect the music. It leaves more static.
    gentler    The gentle network, trained to avoid every change of the music above 1 dB.
    gentle_live, gentler_live  The gentle and gentler networks, trained for the plugin.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

SR = 48000
WINDOW, HOP = 2048, 1024
BINS = 848  # 19.9 kHz
SLOW = 0.98  # the slow average remembers about a second
MODELS = Path(__file__).parent / "models"

# What the networks do with a block. In a pause they must not forget the static, and not get used
# to the quiet. A short gap is different: static that goes on is easy to hear there. The plugin
# learns at first, and goes back to what it knew when the gap turns out to be a pause
# (notice() in plugin/Cleaner.cpp). TRY and HOLD do the same here.
SKIP = 0  # silence: leave it alone
HOLD = 1  # in a pause: clean it with what was known before the pause
TRY = 2  # the first moments of a pause: learn from it, but only until HOLD
LEARN = 3  # music, and short gaps
RESTART = 4  # like LEARN, but forget everything before
SHORTEST_PAUSE = 12  # blocks (0.25 seconds)
PAUSE_DB = -30.0  # a block this much quieter than the music is a pause (clean.py --pause)
MUCH_LOUDER = 1e3  # 30 dB: everything before was only the noise before the music
SILENT = 1e-5  # no sample above -100 dB: nothing is playing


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


def pause_rules(loud, silent):
    """The rule of every block (LEARN, TRY, HOLD or SKIP), from two lists of true or false."""
    rules, gap = [], []
    for i, (music, nothing) in enumerate(zip([*loud, True], [*silent, False])):
        rules.append(SKIP if nothing else LEARN)
        if nothing:
            continue
        if not music:
            gap.append(i)
            continue
        if len(gap) > SHORTEST_PAUSE:
            for number, block in enumerate(gap):
                rules[block] = TRY if number < SHORTEST_PAUSE else HOLD
        gap = []
    return rules[:-1]


def tries(rule):
    """(start, end) of all the parts with TRY."""
    edges = torch.diff((rule == TRY).int(), prepend=rule.new_zeros(1), append=rule.new_zeros(1))
    return zip(torch.nonzero(edges == 1)[:, 0].tolist(), torch.nonzero(edges == -1)[:, 0].tolist())


def slow_average(level, rule=None):
    """Average of the past for every frequency. It starts at the first block."""
    if rule is not None and (rule != LEARN).any():
        learn = rule == LEARN
        known = torch.cat([torch.zeros_like(level[:, :1]), slow_average(level[:, learn])], 1)
        count = torch.cumsum(learn, 0)  # how many blocks it has learnt from
        weight = torch.clamp(1 / (count + 1), min=1 - SLOW)[:, None]
        out = torch.where(learn[:, None], known[:, count], torch.lerp(known[:, count], level, weight))
        for start, end in tries(rule):
            for i in range(start + 1, end):
                weight = max(1 - SLOW, 1 / (int(count[i]) + i - start + 1))
                out[:, i] = torch.lerp(out[:, i - 1].clone(), level[:, i], weight)
        return out
    if level.shape[1] == 0:
        return level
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
    """Scale every change from one spectrum to another in dB (0 = nothing, 1 = all of it, 2 = twice as much).

    Above 1, only what makes it quieter gets stronger. The same as correct() in plugin/Cleaner.cpp."""
    ratio = (after.abs() + 1e-9) / (before.abs() + 1e-9)
    turn = torch.angle(after * before.conj())
    strength = torch.as_tensor(strength, dtype=ratio.dtype, device=ratio.device)
    less = strength.clamp(max=1)
    return before * torch.polar(ratio ** torch.where(ratio > 1, less, strength), less * turn)


def block_powers(x):
    """(power of the newest half of every block, is it silent), for (batch, samples)."""
    blocks = nn.functional.pad(x, (WINDOW - HOP, WINDOW)).unfold(-1, WINDOW, HOP)
    return torch.mean(blocks[..., HOP:].double() ** 2, -1), blocks.abs().amax(-1) < SILENT


def follow_loudness(x, pause_db=PAUSE_DB):
    """(volume, rule) of every block when the loudness is only known up to now.

    The plugin does the same (updateVolume in plugin/Cleaner.cpp). x is (batch, samples).
    """
    quiet = 10 ** (pause_db / 10)
    volumes, rules = [], []
    for powers, silent in zip(*(v.tolist() for v in block_powers(x))):
        power, count, volume, loud, again = 0.0, 0, [], [], []
        for now, nothing in zip(powers, silent):
            loud.append(count == 0 or now >= quiet * power)
            if loud[-1] and not nothing:  # a pause does not change the volume
                # So much louder than everything before? Then that was only the noise before the music.
                if count > 0 and now > MUCH_LOUDER * max(power, 1e-10):
                    again.append(len(loud) - 1)
                    count = 0
                count += 1
                power += max(1 / 280, 1 / count) * (now - power)
            volume.append(0.1 / max(power, 1e-10) ** 0.5)
        volumes.append(volume)
        rules.append(pause_rules(loud, silent))
        for i in again:
            rules[-1][i] = RESTART
    return torch.tensor(volumes, dtype=torch.float32, device=x.device), torch.tensor(rules, device=x.device)


def look(spectrum, volume=None, rule=None, times=None):
    """What the networks see. Returns (features, steady spectrum, slow average level).

    If the volume changes from block to block, the slow average moves along with it.
    """
    s = spectrum[..., :BINS]
    level = torch.log(s.abs() + 1e-5)
    change = 0 if volume is None else torch.log(volume)[..., None]
    slow = slow_average(level - change, rule) + change
    around = nn.functional.avg_pool1d(slow, 25, 1, 12, count_include_pad=False)
    # Turn every frequency back by its own speed: a constant tone then nearly stands still.
    t = (torch.arange(s.shape[1], device=s.device) if times is None else times)[:, None]
    number = torch.arange(BINS, device=s.device)
    turn = torch.exp(-2j * torch.pi * ((t * number * HOP) % WINDOW) / WINDOW)
    steady = s * turn
    shape = steady / torch.exp(slow)  # compared with its usual level
    shape = shape / (1 + shape.abs())
    features = torch.stack([level / 4, level - slow, slow - around, shape.real, shape.imag], 1)
    return features, steady, slow, turn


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

    def forward(self, spectrum, volume=None, rule=None, times=None):
        """rule is SKIP, HOLD, TRY, LEARN or RESTART for every block: (time), or (batch, time).

        times are the numbers of the blocks, if some were left out.
        """
        if rule is not None and rule.dim() == 2:
            if (rule == LEARN).all():
                return self(spectrum, volume)
            return torch.cat([self(spectrum[i : i + 1], None if volume is None else volume[i : i + 1], r)
                              for i, r in enumerate(rule)])
        if rule is not None and (rule == SKIP).any():
            use = torch.nonzero(rule != SKIP)[:, 0]
            out = spectrum.clone()
            if len(use):
                out[:, use] = self(spectrum[:, use], None if volume is None else volume[:, use], rule[use], use)
            return out
        if rule is not None and (rule == RESTART).any():
            times = torch.arange(len(rule), device=rule.device) if times is None else times
            starts = [0, *torch.nonzero(rule == RESTART)[:, 0].tolist(), len(rule)]
            return torch.cat([self(spectrum[:, a:b], None if volume is None else volume[:, a:b],
                                   rule[a:b].clamp(max=LEARN), times[a:b])
                              for a, b in zip(starts[:-1], starts[1:]) if b > a], 1)
        if rule is not None and (rule == LEARN).all():
            rule = None
        features, steady, slow, turn = look(spectrum, volume, rule=rule, times=times)
        batch, channels, time, bins = features.shape

        def per_moment(module, h):  # look across frequencies
            return module(h.transpose(1, 2).reshape(batch * time, -1, bins)) \
                .reshape(batch, time, -1, bins).transpose(1, 2)

        def remember(module, h):  # every frequency has its own memory
            h = h.permute(0, 3, 2, 1).reshape(batch * bins, time, -1)
            if rule is None:
                h, _ = module(h)
            else:  # HOLD sees the memory of the last LEARN block, and leaves it as it is
                learn = rule == LEARN
                memory = h.new_zeros(len(h), 1 + int(learn.sum()), module.hidden_size)
                if learn.any():
                    memory[:, 1:] = module(h[:, learn])[0]
                last = torch.cumsum(learn, 0)
                out = memory[:, last]
                once = rule == HOLD
                if once.any():
                    now, old = h[:, once].reshape(-1, 1, h.shape[-1]), out[:, once].reshape(1, -1, module.hidden_size)
                    out[:, once] = module(now, old)[0].reshape(len(h), -1, module.hidden_size)
                for start, end in tries(rule):
                    out[:, start:end] = module(h[:, start:end], memory[:, last[start]][None].contiguous())[0]
                h = out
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


KINDS = ("elaborate", "live", "gentle", "gentler", "gentle_live", "gentler_live")
LIVE_KINDS = ("live", "gentle_live", "gentler_live", "gentler_live_v2", "bigger_gentler_live")  # these follow the loudness, like the plugin


def load(kind):
    weights = torch.load(MODELS / f"{kind}.pt", weights_only=True, map_location="cpu")
    model = Elaborate(len(weights["before.0.bias"]), len(weights["memory1.bias_ih_l0"]) // 3)
    model.load_state_dict(weights)
    return model.eval()


def grow(small, size, memory):
    """A bigger network that does exactly the same at first, to continue the training with.

    What is new listens to everything, but nothing old listens to it yet.
    """
    def places(old, new, blocks=1):  # where the old numbers go, if there are several blocks of them
        return torch.cat([torch.arange(old) + i * new for i in range(blocks)])

    s, m = small.memory1.input_size, small.memory1.hidden_size
    if size < s or memory < m:
        raise ValueError("The new network must not be smaller")
    big = Elaborate(size, memory)
    channels = {5: torch.arange(5), 4: torch.arange(4), s: places(s, size), m: places(m, memory),
                3 * m: places(m, memory, 3), s + m: torch.cat([places(s, size), size + places(m, memory)])}
    if len(channels) < 6:
        raise ValueError("The sizes of the old network are ambiguous")
    old = small.state_dict()
    with torch.no_grad():
        for name, v in big.named_parameters():
            rows = channels[old[name].shape[0]]
            if v.dim() == 1:
                v[rows] = old[name]
            else:
                v[rows] = 0
                v[rows[:, None], channels[old[name].shape[1]]] = old[name]
    return big


def music_power(x, pause_db=PAUSE_DB):
    """The average power of x (one channel) without its pauses."""
    powers = block_powers(torch.from_numpy(np.asarray(x, float))[None])[0][0].numpy()
    return float(np.mean(powers[powers >= 10 ** (pause_db / 10) * np.mean(powers)]))


def clean_up(x, sr, model, power=None, pause_db=PAUSE_DB, listen=0):
    """Clean one channel.

    If x is a part of a file, power is the music_power() of the whole file. The first samples
    (listen) are only there to learn from, so the pauses in them are left out.
    """
    if sr != SR:
        raise ValueError(f"The networks were trained at {SR} Hz, not {sr} Hz")
    if len(x) == 0 or not np.any(x):
        return x
    powers, silent = (v[0] for v in block_powers(torch.from_numpy(np.asarray(x, float))[None]))
    loud = (powers >= 10 ** (pause_db / 10) * (power or music_power(x, pause_db))) & ~silent
    if not loud.any():  # only a pause: nothing to compare with
        return x
    volume = 0.1 / np.sqrt(powers[loud].mean().item())  # the same loudness as in training
    rule = torch.tensor(pause_rules(loud.tolist(), silent.tolist()))
    early = HOP * (torch.arange(len(rule)) + 1) <= listen
    rule[early & (rule != LEARN)] = SKIP
    with torch.inference_mode():
        wave = torch.from_numpy(np.asarray(x * volume, dtype=np.float32))[None]
        y = to_audio(model(to_spectrum(wave), rule=rule), len(x))
    return y[0].numpy().astype(float) / volume
