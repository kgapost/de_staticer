"""Train the neural networks on random music that is not in the test set.

    python train.py data                     make the training audio (a few minutes)
    python train.py simple --minutes 15      train the simple network
    python train.py elaborate --minutes 45   train the elaborate network
    python train.py live-data                make longer training audio for the plugin
    python train.py live --minutes 45        train the network for the plugin
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import make_test_audio as audio

DATA = Path(__file__).parent / "training_audio"
EXAMPLES = 900
CHECKS = 24  # extra examples that are only used to watch the progress
SECONDS = 8
CLIP = 6 * audio.SR  # length of one training clip
BATCH = 4

# For the live network. It starts from the elaborate network.
LIVE_EXAMPLES = 600
LIVE_FIRST_SEED = 2000
LIVE_SECONDS = 32
LIVE_CLIP = 24 * audio.SR
SWITCH = 0.5  # share of the clips in which other music starts at some moment


def make_example(seed, seconds=SECONDS):
    """One random piece of music with one random problem, as (input, clean)."""
    rng = np.random.default_rng([seed, 99])
    clean, notes = audio.make_music(seed, audio.STYLES[seed % 3], seconds)
    problem = rng.choice(audio.PROBLEMS, p=[0.1, 0.25, 0.25, 0.15, 0.25])
    x, _ = audio.make_problem(clean, notes, seed, problem)
    volume = 0.9 / max(np.max(np.abs(x)), np.max(np.abs(clean)))
    return np.round(np.stack([x, clean]) * volume * 32767).astype(np.int16)


def make_live_example(seed):
    return make_example(seed, LIVE_SECONDS)


def make_data(live=False):
    DATA.mkdir(exist_ok=True)
    first, total = (LIVE_FIRST_SEED, LIVE_EXAMPLES + CHECKS) if live else (0, EXAMPLES + CHECKS)
    assert first + total < audio.FIRST_TEST_SEED
    name, make = ("live.npy", make_live_example) if live else ("audio.npy", make_example)
    out = np.lib.format.open_memmap(DATA / name, "w+", np.int16,
                                    (total, 2, (LIVE_SECONDS if live else SECONDS) * audio.SR))
    start = time.time()
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for i, example in enumerate(pool.map(make, range(first, first + total), chunksize=4)):
            out[i] = example
            if i % 100 == 99:
                print(f"{i + 1}/{total} examples, {time.time() - start:.0f} s", flush=True)
    out.flush()


def train(kind, minutes, threads=4, device=None, clean_share=0.0, harm=0.05, out=None):
    import torch

    from neural import KINDS, MODELS, follow_loudness, load, to_spectrum

    torch.set_num_threads(threads)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    # On a graphics card all audio is loaded first (1.4 GB). Otherwise it stays on the disk.
    live = kind == "live"
    data = torch.from_numpy(np.load(DATA / ("live.npy" if live else "audio.npy"), mmap_mode="c")).to(device)
    model = (load("elaborate").train() if live else KINDS[kind]()).to(device)
    examples, length = (LIVE_EXAMPLES, LIVE_CLIP) if live else (EXAMPLES, CLIP)
    print(kind, sum(p.numel() for p in model.parameters()), "parameters on", device, flush=True)
    best_rate = 1e-3 if live else 3e-3
    optimizer = torch.optim.AdamW(model.parameters(), best_rate, weight_decay=1e-4)

    def batch(rows, starts, clean_share=0.0):
        clips = torch.stack([data[r, :, s : s + CLIP] for r, s in zip(rows, starts)]).float() / 32767
        clips = 0.1 * clips / (torch.sqrt(torch.mean(clips[:, :1] ** 2, -1, keepdim=True)) + 1e-4)
        for i in np.flatnonzero(rng.random(len(rows)) < clean_share):  # nothing to repair here
            clips[i, 0] = clips[i, 1]
        return to_spectrum(clips[:, 0]), to_spectrum(clips[:, 1])

    def live_batch(rows, rng):
        """Long clips. In some, one to three times, other music starts."""
        clips = torch.zeros(len(rows), 2, LIVE_CLIP, device=device)
        for i, row in enumerate(rows):
            cuts = [0, LIVE_CLIP]
            if rng.random() < SWITCH:
                cuts = [0, *sorted(rng.integers(2 * audio.SR, LIVE_CLIP - 2 * audio.SR, rng.integers(1, 4))), LIVE_CLIP]
            for start, end in zip(cuts[:-1], cuts[1:]):
                source = data[row, :, (s := rng.integers(data.shape[2] - (end - start))) : s + end - start]
                clips[i, :, start:end] = source.float() / 32767 * 10 ** (rng.uniform(-10, 0) / 20)
                row = rng.integers(LIVE_EXAMPLES) if row < LIVE_EXAMPLES else rng.integers(LIVE_EXAMPLES, len(data))
        volume = follow_loudness(clips[:, 0])
        return *(to_spectrum(c) * volume[..., None] for c in (clips[:, 0], clips[:, 1])), volume

    def loss_of(x, clean, *volume):
        """Difference in loudness and in shape. Quiet sounds count too (power 0.3)."""
        y = model(x, *volume)
        small = 1e-6
        y_size, c_size, x_size = ((s.real**2 + s.imag**2 + small) ** 0.5 for s in (y, clean, x))
        loudness = (y_size**0.3 - c_size**0.3) ** 2
        shape = (y * y_size**-0.7 - clean * c_size**-0.7).abs() ** 2
        # Moments where the problem is really there count more.
        weight = 1 + 3 * (x_size > 1.4 * c_size)
        loss = torch.mean(weight * (loudness + 0.5 * shape))
        # The part above hardly notices small changes of loud music. This part does.
        # The root keeps a few very bad examples from deciding everything.
        wrong = ((y - clean).abs() ** 2).sum((1, 2)) / (clean.abs() ** 2).sum((1, 2))
        return loss + harm * torch.mean((wrong + 1e-6) ** 0.5)

    def check():
        model.eval()
        with torch.inference_mode():
            rows, same = np.arange(examples, examples + CHECKS), np.random.default_rng(1)
            values = [loss_of(*(live_batch(r, same) if live else batch(r, [0] * len(r)))).item()
                      for r in np.split(rows, CHECKS // BATCH)]
        model.train()
        return float(np.mean(values))

    out = Path(out or MODELS / f"{kind}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    start, step, best, last_check = time.time(), 0, np.inf, 0.0
    print(f"before training: {check():.5f}", flush=True)
    while True:
        done = (time.time() - start) / (60 * minutes)
        if done >= 1 or time.time() - last_check > 60 * minutes / 15:
            value, last_check = check(), time.time()
            print(f"{(time.time() - start) / 60:5.1f} min, step {step}: {value:.5f}", flush=True)
            if value < best:
                best = value
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out)
        if done >= 1:
            break
        for group in optimizer.param_groups:  # warm up, then slow down smoothly
            group["lr"] = best_rate * min(1, (step + 1) / 100) * (0.02 + 0.98 * np.cos(done * np.pi / 2) ** 2)
        rows = rng.integers(examples, size=BATCH)
        loss = loss_of(*(live_batch(rows, rng) if live else
                         batch(rows, rng.integers(data.shape[2] - length, size=BATCH), clean_share)))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
    print(f"best: {best:.5f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["data", "simple", "elaborate", "live-data", "live"])
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", help="cuda or cpu (default: cuda if there is one)")
    parser.add_argument("--clean-share", type=float, default=0.0,
                        help="replace this share of the inputs by clean music")
    parser.add_argument("--harm", type=float, default=0.05,
                        help="how much every change of the music is punished")
    parser.add_argument("--out", help="where to save the network (default: models/)")
    args = parser.parse_args()
    if args.what in ("data", "live-data"):
        make_data(args.what == "live-data")
    else:
        train(args.what, args.minutes, args.threads, args.device, args.clean_share, args.harm, args.out)
