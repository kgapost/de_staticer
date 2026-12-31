"""Train the neural networks on random music that is not in the test set.

    python train.py data                     make the training audio (a few minutes)
    python train.py elaborate --minutes 45   train the elaborate network
    python train.py live-data                make longer training audio for the plugin
    python train.py live --minutes 45        train the network for the plugin
    python train.py hard-data                make long training audio with difficult static
    python train.py static-data              make long training audio with noise, bands and subtle static
    python train.py gentle --minutes 40      train the network that protects the music
    python train.py gentler --minutes 50     train the one that avoids every change above 1 dB
    python train.py more-data                make more difficult static, more varied music, bass,
                                             cleaner guitars, and music with pauses
    python train.py bigger_gentler --minutes 180   gentler with twice as many numbers
    python train.py bigger_gentler_live --minutes 150
    python train.py gentler_live --minutes 150   the same for the plugin (gentle_live: gentle for the plugin)
"""
import argparse
import os
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import make_test_audio as audio
from hard_audio import (make_bass_example, make_crunch_example, make_hard_example, make_pauses_example,
                        make_static_example, make_varied_example)

DATA = Path(__file__).parent / "training_audio"
STRICT_DB = 0.7  # a little below the goal of 1 dB
CHECKS = 24  # extra examples per set that are only used to watch the progress
BATCH = 4

# Every set of training audio: first seed, number of examples, length in seconds.
SETS = {"audio": (0, 900, 8), "live": (2000, 600, 32), "hard": (3000, 900, 40), "static": (4000, 900, 40),
        "hard2": (20000, 900, 40), "static2": (30000, 900, 40), "varied": (40000, 900, 40), "pauses": (50000, 900, 40),
        "bass": (70000, 900, 40), "crunch": (10000, 900, 40)}
MAKERS = {"hard": make_hard_example, "hard2": make_hard_example, "static": make_static_example,
          "static2": make_static_example, "varied": make_varied_example, "pauses": make_pauses_example,
          "bass": make_bass_example, "crunch": make_crunch_example}


@dataclass
class Recipe:
    """How a network is trained."""
    data: tuple  # the sets it learns from, all equally often
    clip: float  # length of one training clip in seconds
    start: str = ""  # the network it starts from
    rate: float = 3e-3  # learning rate at the beginning
    switch: float = 0.0  # share of the clips in which other music starts at some moment
    clean_share: float = 0.0  # share of the clips that get clean music, with nothing to repair
    harm: float = 0.05  # how much every difference from the clean music is punished
    protect: float = 0.0  # how much damage to the music is punished, but not static that is left
    strict: float = 0.0  # how much every change of the music above the limit is punished
    limit: float = STRICT_DB  # in dB
    batch: int = BATCH
    size: int = 24  # channels of the network
    memory: int = 32  # numbers that it remembers for every frequency, twice


RECIPES = {
    "elaborate": Recipe(("audio",), 6),
    "live": Recipe(("live",), 24, "elaborate", 1e-3, switch=0.5),
    "gentle": Recipe(("live", "hard"), 12, "elaborate", 1e-3, switch=0.25, clean_share=0.2, protect=0.6),
    "gentle_live": Recipe(("live", "hard", "static", "static"), 18, "gentle", 1e-3, switch=0.5, clean_share=0.2,
                          protect=0.6, batch=2),
    "gentler": Recipe(("live", "hard", "static", "static"), 12, "gentle", 1e-3, switch=0.25, clean_share=0.2,
                      protect=0.6, strict=2),
    "gentler_live": Recipe(("live", "live", "live", "hard", "hard", "hard2", "static", "static2", "varied", "varied",
                            "bass", "bass", "crunch", "pauses"), 18, "gentler", 5e-4, switch=0.5, clean_share=0.2,
                           protect=0.6, strict=2, batch=2),
    # Twice as many numbers. Not used: hardly better, twice as slow, and the plugin cannot load them.
    "bigger_gentler": Recipe(("live", "hard", "hard2", "static", "static2", "static2", "varied", "varied", "bass", "bass",
                              "crunch", "crunch"), 12, "gentler", 1e-3, switch=0.25, clean_share=0.2, protect=0.6,
                             strict=2, size=32, memory=48),
    "bigger_gentler_live": Recipe(("live", "hard", "hard2", "static", "static2", "static2", "varied", "varied", "bass", "bass",
                                   "crunch", "crunch", "pauses", "pauses"), 18, "bigger_gentler", 1e-3, switch=0.5,
                                  clean_share=0.2, protect=0.6, strict=2, batch=2, size=32, memory=48),
}
BROKEN_STEPS = 5  # so many invalid steps in the last 50 mean that the training broke
BROKEN_CHECK = 1.5  # the same for a check that is so many times worse than the best one


def make_example(job):
    """One random piece of music with one random problem, as (input, clean)."""
    name, seed = job
    seconds = SETS[name][2]
    if name in MAKERS:
        x, clean = MAKERS[name](seed, seconds)
    else:
        rng = np.random.default_rng([seed, 99])
        clean, notes = audio.make_music(seed, audio.STYLES[seed % 3], seconds)
        problem = rng.choice(audio.PROBLEMS, p=[0.1, 0.25, 0.25, 0.15, 0.25])
        x, _ = audio.make_problem(clean, notes, seed, problem)
    volume = 0.9 / max(np.max(np.abs(x)), np.max(np.abs(clean)))
    return np.round(np.stack([x, clean]) * volume * 32767).astype(np.int16)


def make_data(name):
    DATA.mkdir(exist_ok=True)
    first, examples, seconds = SETS[name]
    total = examples + CHECKS
    assert first + total < audio.FIRST_TEST_SEED
    out = np.lib.format.open_memmap(DATA / f"{name}.npy", "w+", np.int16, (total, 2, seconds * audio.SR))
    start = time.time()
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 6)) as pool:
        for i, example in enumerate(pool.map(make_example, [(name, first + i) for i in range(total)], chunksize=4)):
            out[i] = example
            if i % 100 == 99:
                print(f"{i + 1}/{total} examples, {time.time() - start:.0f} s", flush=True)
    out.flush()


def load_songs(shortest):
    """The songs of real_audio.py: {"train": [...], "check": [...]}, each (static or clean, samples).

    There are 4 versions with artificial static (MADE). The one with the real static is in the
    list 4 times, so both kinds are used equally often.
    """
    songs = {part: [np.load(p, mmap_mode="r") for p in sorted((DATA / "real" / part).glob("*.npy"))
                    for _ in range(4 if p.stem.endswith("_real") else 1)]
             for part in ("train", "check")}
    songs = {part: [s for s in some if s.shape[1] >= shortest] for part, some in songs.items()}
    if not all(songs.values()):
        raise SystemExit("There are not enough real songs. Run: python real_audio.py")
    return songs


def song_piece(songs, size, rng):
    """A random part of a random song. Often its static gets louder or quieter."""
    song = songs[rng.integers(len(songs))]
    start = rng.integers(song.shape[1] - size + 1)
    x, clean = np.array(song[:, start : start + size])
    if rng.random() < 0.5:
        x = clean + rng.uniform(0.2, 1.5) * (x - clean)
    return np.stack([x, clean]) * min(1, 0.9 / max(abs(x).max(), abs(clean).max(), 1e-9))


def power(s):
    """Squared size of complex numbers. Unlike abs() ** 2, it can also be learnt from near zero."""
    return s.real**2 + s.imag**2


def damage(y, clean, x):
    """What is wrong with y, apart from static that is left over.

    Leaving static in moves y from the clean sound towards the input x, on a straight line.
    Everything beside that line is music that was lost or changed. All are complex spectra.
    """
    static = x - clean
    left = ((y - clean) * static.conj()).real / (power(static) + 1e-12)
    return y - clean - left.clamp(0, 1) * static


def third_octaves(bins, hz):
    """(first, end) of the bins in every third of an octave. The lowest bands are a little wider."""
    edges = [1]
    while edges[-1] < bins:
        edges.append(min(bins, max(edges[-1] + 2, round(edges[-1] * 2 ** (1 / 3)))))
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if a * hz >= 40]


def too_much(y, clean, x, limit=STRICT_DB):
    """By how many dB the music changed more than the limit, for every moment and third of an octave.

    Static that is left over does not count. Music 50 dB below the loudest is left out (0).
    """
    import torch
    from neural import BINS, SR, WINDOW

    after = power(clean + damage(y, clean, x))
    before = power(clean)
    bands = third_octaves(BINS, SR / WINDOW)
    a, b = (torch.stack([s[..., i:j].sum(-1) for i, j in bands], -1) for s in (before, after))
    heard = a > 1e-5 * a.amax((1, 2), keepdim=True)
    a = a + 1e-12
    change = 10 * torch.log10(b / a + 1e-3)  # at most 30 dB down, so no single moment decides everything
    return torch.relu(change.abs() - limit) * heard


def train(kind, minutes, recipe, threads=4, device=None, out=None):
    import torch

    from neural import LIVE_KINDS, Elaborate, MODELS, follow_loudness, grow, load, to_spectrum

    torch.set_num_threads(threads)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = {name: np.load(DATA / f"{name}.npy", mmap_mode="r") for name in recipe.data if name != "real"}
    length = int(recipe.clip * audio.SR)
    songs = load_songs(length) if "real" in recipe.data else None
    model = load(recipe.start) if recipe.start else Elaborate(recipe.size, recipe.memory)
    if (model.memory1.input_size, model.memory1.hidden_size) != (recipe.size, recipe.memory):
        model = grow(model, recipe.size, recipe.memory)
    model = model.train().to(device)
    print(kind, sum(p.numel() for p in model.parameters()), "parameters on", device, recipe, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), recipe.rate, weight_decay=1e-4)

    used = Counter()  # how many pieces came from every set

    def piece(size, rng, checking):
        """A random part of a random example."""
        name = rng.choice([n for n in recipe.data if n == "real" or data[n].shape[2] >= size])
        if not checking:
            used[str(name)] += 1
        if name == "real":
            return torch.from_numpy(song_piece(songs["check" if checking else "train"], size, rng)).to(device)
        examples = SETS[name][1]
        row = rng.integers(examples, examples + CHECKS) if checking else rng.integers(examples)
        start = rng.integers(data[name].shape[2] - size + 1)
        return torch.from_numpy(np.array(data[name][row, :, start : start + size])).to(device).float() / 32767

    def batch(rng, checking=False):
        """Random clips. In some, one to three times, other music starts."""
        clips = torch.zeros(recipe.batch, 2, length, device=device)
        for clip in clips:
            cuts = [0, length]
            if rng.random() < recipe.switch:
                cuts[1:1] = sorted(rng.integers(2 * audio.SR, length - 2 * audio.SR, rng.integers(1, 4)))
            for start, end in zip(cuts[:-1], cuts[1:]):
                change = 10 ** (rng.uniform(-10, 0) / 20) if recipe.switch else 1
                clip[:, start:end] = piece(end - start, rng, checking) * change
            if rng.random() < recipe.clean_share:
                clip[0] = clip[1]
        if kind in LIVE_KINDS:  # the loudness is only known up to now
            volume, rule = follow_loudness(clips[:, 0])
            return *(to_spectrum(c) * volume[..., None] for c in (clips[:, 0], clips[:, 1])), volume, rule
        clips = 0.1 * clips / (torch.sqrt(torch.mean(clips[:, :1] ** 2, -1, keepdim=True)) + 1e-4)
        return to_spectrum(clips[:, 0]), to_spectrum(clips[:, 1])

    def loss_of(x, clean, *volume):
        """Difference in loudness and in shape. Quiet sounds count too (power 0.3)."""
        y = model(x, *volume)
        small = 1e-6
        y_size, c_size, x_size = ((power(s) + small) ** 0.5 for s in (y, clean, x))
        loudness = (y_size**0.3 - c_size**0.3) ** 2
        shape = power(y * y_size**-0.7 - clean * c_size**-0.7)
        # Moments where the problem is really there count more.
        weight = 1 + 3 * (x_size > 1.4 * c_size)
        loss = torch.mean(weight * (loudness + 0.5 * shape))
        # The part above hardly notices small changes of loud music. This part does.
        # The root keeps a few very bad examples from deciding everything.
        music = power(clean).sum((1, 2)) + small
        for weight, wrong in ((recipe.harm, y - clean), (recipe.protect, damage(y, clean, x))):
            loss = loss + weight * torch.mean((power(wrong).sum((1, 2)) / music + small) ** 0.5)
        if recipe.strict:
            loss = loss + recipe.strict * torch.mean(too_much(y, clean, x, recipe.limit))
        return loss

    def check():
        model.eval()
        with torch.inference_mode():
            same = np.random.default_rng(1)
            values = [loss_of(*batch(same, True)).item() for _ in range(3 * CHECKS * len(set(recipe.data)) // recipe.batch)]
        model.train()
        return float(np.mean(values))

    out = Path(out or MODELS / f"{kind}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    start, step, skipped, best, last_check = time.time(), 0, 0, np.inf, 0.0
    print(f"before training: {check():.5f}", flush=True)

    def copy():
        return {k: v.detach().clone() for k, v in model.state_dict().items()}

    # If the training breaks, it goes back to the last good network and continues more slowly.
    good, speed, begin, invalid = copy(), 1.0, 0, deque(maxlen=50)
    while True:
        done = (time.time() - start) / (60 * minutes)
        if done >= 1 or time.time() - last_check > 60 * minutes / 15:
            value, last_check = check(), time.time()
            print(f"{(time.time() - start) / 60:5.1f} min, step {step}: {value:.5f} {dict(used)}", flush=True)
            broken = not value <= BROKEN_CHECK * best  # also if it is not a number
            if value < best:
                best = value
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out)
            if not broken:
                good = copy()
        if done >= 1:
            break
        if broken or sum(invalid) >= BROKEN_STEPS:
            speed /= 2
            print(f"step {step}: broken, back to the last good network with speed {speed}", flush=True)
            model.load_state_dict(good)
            optimizer = torch.optim.AdamW(model.parameters(), recipe.rate, weight_decay=1e-4)
            begin, broken = step, False
            invalid.clear()
        for group in optimizer.param_groups:  # warm up, then slow down smoothly
            group["lr"] = speed * recipe.rate * min(1, (step - begin + 1) / 100) * (0.02 + 0.98 * np.cos(done * np.pi / 2) ** 2)
        loss = loss_of(*batch(rng))
        optimizer.zero_grad()
        loss.backward()
        valid = bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
        invalid.append(not valid)
        if valid:
            optimizer.step()
        else:  # one invalid step would ruin the network for good
            skipped += 1
            print(f"step {step}: invalid, skipped ({skipped} so far), loss {loss.item()}", flush=True)
        step += 1
    print(f"best: {best:.5f}. Pieces from every set: {dict(used)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["data", "live-data", "hard-data", "static-data", "more-data", *RECIPES])
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", help="cuda or cpu (default: cuda if there is one)")
    parser.add_argument("--out", help="where to save the network (default: models/)")
    recipe = parser.add_argument_group("changes to the recipe (see Recipe in this file)")
    recipe.add_argument("--data", nargs="+", choices=[*SETS, "real"])
    recipe.add_argument("--clip", type=float)
    recipe.add_argument("--start", choices=RECIPES)
    for name in ("--rate", "--switch", "--clean-share", "--harm", "--protect", "--strict", "--limit"):
        recipe.add_argument(name, type=float)
    for name in ("--batch", "--size", "--memory"):
        recipe.add_argument(name, type=int)
    args = parser.parse_args()
    if args.what == "more-data":
        for name in ("hard2", "static2", "varied", "bass", "crunch", "pauses"):
            make_data(name)
    elif args.what.endswith("data"):
        make_data({"data": "audio", "live-data": "live", "hard-data": "hard", "static-data": "static"}[args.what])
    else:
        changes = {k: v for k, v in vars(args).items() if k in Recipe.__annotations__ and v is not None}
        train(args.what, args.minutes, replace(RECIPES[args.what], **changes), args.threads, args.device, args.out)
