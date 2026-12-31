"""Check the C++ engine of the plugin against the Python network, on the test audio.

    python plugin/check_engine.py path/to/try_engine

1. Both must give the same sound with all three networks, with a fixed volume and when following the loudness,
   also when there is noise before the music, and silent or noisy pauses in it.
2. The plugin cannot know the loudness of the whole file. How much quality does that cost?
3. Ten minutes without a break: does it still work as well at the end?
4. At 96 kHz it must do the same as at 48 kHz, and leave everything above 20 kHz alone.
5. The methods without a network. They exist only in C++.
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
from clean import resample
from measure import average, score
from wav import read_wav

AUDIO = HERE.parent / "test_audio"
SR = neural.SR


def engine(x, buffer_size=64, volume=None, rate=SR, strength=1, pause=neural.PAUSE_DB, network="network.bin"):
    """Return (cleaned audio, (average, 99.9 %, highest) load of one core in %)."""
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "in.f32", Path(folder) / "out.f32"
        np.asarray(x, "<f4").tofile(source)
        command = [sys.argv[1], HERE / network if "." in network else network, source, target, str(buffer_size)]
        done = subprocess.run(command + [repr(float(volume or 0)), str(rate), str(strength), str(pause)],
                              check=True, capture_output=True, text=True)
        return np.fromfile(target, "<f4").astype(float), tuple(map(float, done.stdout.split()))


def python_live(x, model, strength=1, pause=neural.PAUSE_DB):
    """The Python network, following the loudness like the plugin."""
    with torch.inference_mode():
        wave = torch.from_numpy(np.asarray(x, np.float32))[None]
        volume, rule = neural.follow_loudness(wave, pause)
        before = neural.to_spectrum(wave) * volume[..., None]
        after = model(before, volume, rule)
        y = (after if strength == 1 else neural.weaken(before, after, strength)) / volume[..., None]
        return neural.to_audio(y, len(x))[0].numpy().astype(float)


def with_pauses(x):
    """Noise before the music, then a silent and a noisy pause."""
    noise = np.random.default_rng(0).standard_normal(3 * SR) * 1e-3 * np.sqrt(np.mean(x**2))
    return np.concatenate([noise, x[: 3 * SR], np.zeros(2 * SR), x[3 * SR : 5 * SR], noise, x[5 * SR : 8 * SR]])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cases = json.loads((AUDIO / "answers.json").read_text(encoding="utf-8"))
    sound = {c["name"]: read_wav(AUDIO / f"{c['name']}.wav")[0] for c in cases}
    model = neural.load("live")

    worst = -np.inf
    tests = [("riff1_mixed", 1), ("lead1_mixed", 64), ("chords2_clean", 777), ("riff2_steady", 4096)]
    sounds = [(sound[name], size) for name, size in tests] + [(with_pauses(sound["chords1_mixed"]), 64)]
    for kind, network in (("live", "network.bin"), ("gentle_live", "gentle.bin"), ("gentler_live", "gentler.bin")):
        net = neural.load(kind)
        for x, size in sounds:
            for python, volume, strength, pause in (
                    (neural.clean_up(x, SR, net), 0.1 / np.sqrt(neural.music_power(x)), 1, neural.PAUSE_DB),
                    (python_live(x, net), None, 1, neural.PAUSE_DB),
                    (python_live(x, net, 0.5, -15), None, 0.5, -15)):
                cpp, _ = engine(x, size, volume, strength=strength, pause=pause, network=network)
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

    loads, differences, above = [], [], []
    for name, size in (("riff1_mixed", 1), ("lead1_mixed", 64), ("chords2_clean", 777), ("riff2_steady", 4096)):
        x = resample(sound[name], SR, 2 * SR)[: 2 * len(sound[name])]
        high = np.fft.rfft(np.random.default_rng(0).standard_normal(len(x)) * 0.01)
        high[np.fft.rfftfreq(len(x), 0.5 / SR) < 30000] = 0
        x += np.fft.irfft(high, len(x))
        y, load = engine(x, size, rate=2 * SR)
        loads.append(load[0])
        # The filter delays the 48 kHz copy by 15 samples, so the network sees other blocks.
        wanted = engine(np.pad(sound[name], (15, 0)), size)[0][15:]
        differences.append(10 * np.log10(np.sum((resample(y, 2 * SR, SR)[: len(wanted)] - wanted) ** 2) / np.sum(wanted**2)))
        change = np.abs(np.fft.rfft((y - x) * np.hanning(len(x)))) ** 2
        above.append(10 * np.log10(np.sum(change[len(change) * 20 // 48 :]) * 2 / len(x) / np.sum(x**2)))
    print(f"4. At 96 kHz: difference from 48 kHz {max(differences):.0f} dB, change above 20 kHz "
          f"{max(above):.0f} dB, load {max(loads[1:]):.0f}%")
    print("5. The second time they hear each piece")
    for method in ("peaks", "variance", "covariance"):
        with ThreadPoolExecutor(8) as pool:
            done = list(pool.map(lambda x: engine(np.concatenate([x, x]), network=method), sound.values()))
        row(f"{method}, load {np.mean([load[0] for _, load in done]):.0f}%", {n: y[len(sound[n]) :] for n, (y, _) in zip(sound, done)})
    if worst > -80 or max(differences) > -60 or max(above) > -70:
        sys.exit("The C++ engine does not match the Python network.")


if __name__ == "__main__":
    main()
