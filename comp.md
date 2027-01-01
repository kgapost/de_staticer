# Comparison of the models

There are six networks: three for files (`clean.py`) and a live variant of each for the plugin. All have the same structure and size (25,700 numbers) and differ only in their training. The baseline is the `elaborate` network.

| Model | Used in | Static removed (%) | Error (dB) | Harm to clean music (dB) | Music changed by more than 1 dB, clean files | Music changed by more than 1 dB, with static | Largest change, clean / with static (dB) |
|---|---|---|---|---|---|---|---|
| *Do nothing* | | 0 | -19.0 | none | 0% | 0% | 0 / 0 |
| **Baseline** (`elaborate`) | `clean.py` | 66 | -23.7 | -42.9 | 0.83% | 2.45% | 16.0 / 18.4 |
| **Baseline live** (`live`) | Plugin, Neural normal | 61 | -23.1 | -43.9 | 2.05% | 3.45% | 24.1 / 24.2 |
| **Gentle** (`gentle`) | `clean.py` | 48 | -21.5 | -63.4 | 0.17% | 0.59% | 3.8 / 18.1 |
| **Gentle live** (`gentle_live`) | Plugin, Neural gentle | 43 | -21.0 | -63.0 | 0.31% | 0.66% | 8.1 / 14.2 |
| **Gentler** (`gentler`) | `clean.py -m gentler` | 34 | -20.6 | -70.6 | 0.00% | 0.17% | 0.4 / 15.1 |
| **Gentler live** (`gentler_live`) | Plugin, Neural gentler | 29 | -20.2 | -68.9 | 0.00% | 0.18% | 0.7 / 15.6 |

Each network works alone here. Two methods of `clean.py` first run method 1 (still peaks), which removes more but also changes the music more:

| Method | Static removed (%) | Error (dB) | Harm to clean music (dB) | Music changed by more than 1 dB, clean files | Music changed by more than 1 dB, with static | Largest change, clean / with static (dB) |
|---|---|---|---|---|---|---|
| `-m combined` (still peaks + baseline) | 73 | -24.5 | -38.6 | 1.73% | 3.11% | 16.6 / 21.6 |
| `-m gentle` (still peaks + gentle) | 60 | -24.0 | -56.6 | 1.07% | 1.93% | 16.5 / 26.2 |

Static removed (%) for each kind of problem, each network alone:

| Model | Steady tones | Tones that follow the loudness | Resonances | Mixed |
|---|---|---|---|---|
| Baseline | 67 | 66 | 60 | 71 |
| Baseline live | 63 | 58 | 57 | 66 |
| Gentle | 58 | 53 | 26 | 57 |
| Gentle live | 53 | 46 | 22 | 53 |
| Gentler | 43 | 34 | 14 | 43 |
| Gentler live | 38 | 31 | 10 | 36 |

## Bass, cleaner guitars and unusual amps

New music of other kinds, 24 pieces of 16 seconds each. All networks have learnt from such music (other pieces of it). Each cell shows the static removed / the share of moments in which **clean** music changed by more than 1 dB:

| Model | Electric bass, clean and distorted | Guitar with less distortion | Varied amps and two instruments |
|---|---|---|---|
| Baseline | 49% / 3.1% | 57% / 3.1% | 62% / 5.2% |
| Baseline live | 46% / 3.7% | 55% / 4.6% | 57% / 5.9% |
| Gentle | 34% / 0.6% | 42% / 0.7% | 48% / 1.2% |
| Gentle live | 32% / 1.0% | 39% / 1.3% | 42% / 1.5% |
| **Gentler** | 20% / 0.01% | 29% / 0.01% | 34% / 0.13% |
| **Gentler live** | 19% / 0.01% | 28% / 0.02% | 29% / 0.11% |

Before January 2027, the baseline networks changed clean bass in 16 to 18% of the moments, and the gentle ones in 3 to 4%.

Error (dB) of the bass with static. Doing nothing gives -24.4, so on average no network makes it worse any more:

| Baseline | Baseline live | Gentle | Gentle live | Gentler | Gentler live |
|---|---|---|---|---|---|
| -24.9 | -24.7 | -24.9 | -24.9 | -24.9 | -24.9 |

## Which one to use

- **Baseline:** when the static disturbs most. It is the only one that removes more than half of the resonances. In `clean.py`, `-m combined` has the lowest error of all.
- **Gentle:** the best balance. In `clean.py`, the error of `-m gentle` is almost as low as the one of `combined`, and it harms clean music far less.
- **Gentler:** when the music must not be touched, and the safest one for bass: Baseline and Gentle can still change a moment of clean bass by 20 to 46 dB. It removes about a third of the static.
- **Live variants:** for the plugin. They remove 4 to 5 points less here, but they were trained to keep working when the music changes, and with a loudness that is only known up to now.

## How to read the tables

- **Static removed:** how much of the problem can no longer be heard above the music. Higher is better.
- **Error:** everything that differs from the clean audio, also static that is left. Lower is better.
- **Harm to clean music:** the same, for files with nothing to repair. Lower is better.
- **Music changed by more than 1 dB:** the share of moments in which the level of the music changed that much. Measured in every third of an octave, about 23 times a second, for music up to 50 dB below the loudest. Static that is left does not count.

Measured on the 30 test files (24 with static, 6 clean, 10 seconds each), except for bass, cleaner guitars and unusual amps. The file networks ran in Python and knew the loudness of the whole file. The live networks ran in the C++ engine of the plugin, and in Python for the other music. All test music is artificial, and nobody has listened to the results yet. More results are in the [README](README.md).
