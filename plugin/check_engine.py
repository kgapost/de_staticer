"""Check the C++ engine of the plugin against the Python network, on the test audio.

    python plugin/check_engine.py path/to/try_engine

1. Both must give the same sound, with a fixed volume and when following the loudness.
2. The plugin cannot know the loudness of the whole file. How much quality does that cost?
3. Ten minutes without a break: does it still work as well at the end?
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import neural
from measure import average, score
from wav import read_wav

AUDIO = HERE.parent / "test_audio"
SR = neural.SR


def engine(x, buffer_size=64, volume=None):
    """Return (cleaned audio, (average, 99.9 %, highest) load of one core in %)."""
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "in.f32", Path(folder) / "out.f32"
        np.asarray(x, "<f4").tofile(source)
        command = [sys.argv[1], HERE / "network.bin", source, target, str(buffer_size)]
        done = subprocess.run(command + ([repr(float(volume))] if volume else []),
                              check=True, capture_output=True, text=True)
        return np.fromfile(target, "<f4").astype(float), tuple(map(float, done.stdout.split()))


def python_live(x, model):
    """The Python network, following the loudness like the plugin."""
    with torch.inference_mode():
        wave = torch.from_numpy(np.asarray(x, np.float32))[None]
        volume = neural.follow_loudness(wave)
        y = model(neural.to_spectrum(wave) * volume[..., None], volume) / volume[..., None]
        return neural.to_audio(y, len(x))[0].numpy().astype(float)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cases = json.loads((AUDIO / "answers.json").read_text(encoding="utf-8"))
    sound = {c["name"]: read_wav(AUDIO / f"{c['name']}.wav")[0] for c in cases}
    model = neural.load("live")

    worst = -np.inf
    for name, size in (("riff1_mixed", 1), ("lead1_mixed", 64), ("chords2_clean", 777), ("riff2_steady", 4096)):
        x = sound[name]
        for python, volume in ((neural.clean_up(x, SR, model), 0.1 / np.sqrt(np.mean(x**2))),
                               (python_live(x, model), None)):
            cpp, _ = engine(x, size, volume)
            worst = max(worst, 10 * np.log10(np.sum((cpp - python) ** 2) / np.sum(python**2)))
    print(f"1. Largest difference between C++ and Python: {worst:.0f} dB")

    def row(label, outputs):
        with ThreadPoolExecutor(8) as pool:
            scores = list(pool.map(lambda c: score(sound[c["clean_name"]], sound[c["name"]],
                                                   outputs[c["name"]], SR), cases))
        problem = [s for s, c in zip(scores, cases) if c["problem"] != "clean"]
        clean = [s for s, c in zip(scores, cases) if c["problem"] == "clean"]
        print(f"   {label:<34}{average(problem, 'removed'):6.0f}%{average(problem, 'lost'):8.1f}"
              f"{average(problem, 'error'):9.1f}{average(clean, 'error'):9.1f}", flush=True)

    print(f"2. {'':<34}removed    lost    error     harm")
    row("Python, knows the whole file", {n: neural.clean_up(x, SR, model) for n, x in sound.items()})
    with ThreadPoolExecutor(8) as pool:
        row("C++, follows the loudness", dict(zip(sound, (y for y, _ in pool.map(engine, sound.values())))))

    names = list(sound)
    order = [names[i] for i in np.random.default_rng(0).permutation(len(names))] * 2
    length = len(sound[names[0]])
    y, load = engine(np.concatenate([sound[n] for n in order]))
    print("3. All pieces in one go, in random order, twice (10 minutes)")
    for part, start in (("minutes 0 to 5", 0), ("minutes 5 to 10", len(names))):
        row(part, {n: y[(start + i) * length : (start + i + 1) * length]
                   for i, n in enumerate(order[: len(names)])})
    print(f"   Load for one channel, 64-sample buffers: {load[0]:.0f}% on average, "
          f"{load[1]:.0f}% in the slowest 1 of 1000 buffers, {load[2]:.0f}% at worst")
    if worst > -80:
        sys.exit("The C++ engine does not match the Python network.")


if __name__ == "__main__":
    main()
