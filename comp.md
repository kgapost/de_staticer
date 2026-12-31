# Comparison of the models

There are six networks: three for files (`clean.py`) and a live variant of each for the plugin. All have the same structure and size (25,700 numbers) and differ only in their training. The baseline is the `elaborate` network.

| Model | Used in | Static removed (%) | Error (dB) | Harm to clean music (dB) | Music changed by more than 1 dB, clean files | Music changed by more than 1 dB, with static | Largest change, clean / with static (dB) |
|---|---|---|---|---|---|---|---|
| *Do nothing* | | 0 | -19.0 | none | 0% | 0% | 0 / 0 |
| **Baseline** (`elaborate`) | `clean.py` | 65 | -23.1 | -41.3 | 1.45% | 2.77% | 13.6 / 18.6 |
| **Baseline live** (`live`) | Plugin, Neural normal | 60 | -23.2 | -43.1 | 1.83% | 3.23% | 18.9 / 21.1 |
| **Gentle** (`gentle`) | `clean.py` | 48 | -21.5 | -63.6 | 0.25% | 0.69% | 10.5 / 17.6 |
| **Gentle live** (`gentle_live`) | Plugin, Neural gentle | 44 | -21.2 | -61.0 | 0.27% | 0.64% | 8.6 / 18.1 |
| **Gentler** (`gentler`) | `clean.py -m gentler` | 34 | -20.6 | -70.6 | 0.00% | 0.17% | 0.4 / 15.1 |
| **Gentler live** (`gentler_live`) | Plugin, Neural gentler | 29 | -20.2 | -68.9 | 0.00% | 0.18% | 0.7 / 15.6 |

Each network works alone here. Two methods of `clean.py` first run method 1 (still peaks), which removes more but also changes the music more:

| Method | Static removed (%) | Error (dB) | Harm to clean music (dB) | Music changed by more than 1 dB, clean files | Music changed by more than 1 dB, with static | Largest change, clean / with static (dB) |
|---|---|---|---|---|---|---|
| `-m combined` (still peaks + baseline) | 72 | -23.7 | -36.4 | 2.35% | 3.75% | 16.6 / 19.8 |
| `-m gentle` (still peaks + gentle) | 60 | -23.9 | -56.1 | 1.14% | 1.98% | 16.5 / 25.7 |

Static removed (%) for each kind of problem, each network alone:

| Model | Steady tones | Tones that follow the loudness | Resonances | Mixed |
|---|---|---|---|---|
| Baseline | 65 | 66 | 57 | 71 |
| Baseline live | 62 | 59 | 57 | 65 |
| Gentle | 57 | 55 | 20 | 58 |
| Gentle live | 51 | 50 | 23 | 52 |
| Gentler | 43 | 34 | 14 | 43 |
| Gentler live | 38 | 31 | 10 | 36 |

## Bass, cleaner guitars and unusual amps

New music of other kinds, 24 pieces of 16 seconds each. Only the gentler networks have learnt from such music (other pieces of it). Each cell shows the static removed / the share of moments in which **clean** music changed by more than 1 dB:

| Model | Electric bass, clean and distorted | Guitar with less distortion | Varied amps and two instruments |
|---|---|---|---|
| Baseline | 49% / 16.1% | 56% / 5.3% | 63% / 9.7% |
| Baseline live | 44% / 17.7% | 54% / 5.1% | 59% / 9.4% |
| Gentle | 34% / 2.9% | 39% / 1.2% | 45% / 2.8% |
| Gentle live | 33% / 3.6% | 39% / 1.9% | 43% / 3.4% |
| **Gentler** | 20% / 0.01% | 29% / 0.01% | 34% / 0.13% |
| **Gentler live** | 19% / 0.01% | 28% / 0.02% | 29% / 0.11% |

Error (dB) of the bass with static. Doing nothing gives -24.4, so only the gentler networks do not make it worse:

| Baseline | Baseline live | Gentle | Gentle live | Gentler | Gentler live |
|---|---|---|---|---|---|
| -14.7 | -15.7 | -22.3 | -22.9 | -24.9 | -24.9 |

## Which one to use

- **Baseline:** when the static disturbs most. It is the only one that removes more than half of the resonances.
- **Gentle:** the best balance. In `clean.py`, `-m gentle` has the lowest error of all.
- **Gentler:** when the music must not be touched, and **always for bass**. It removes about a third of the static.
- **Live variants:** for the plugin. They remove 4 to 5 points less here, but they were trained to keep working when the music changes, and with a loudness that is only known up to now.

## How to read the tables

- **Static removed:** how much of the problem can no longer be heard above the music. Higher is better.
- **Error:** everything that differs from the clean audio, also static that is left. Lower is better.
- **Harm to clean music:** the same, for files with nothing to repair. Lower is better.
- **Music changed by more than 1 dB:** the share of moments in which the level of the music changed that much. Measured in every third of an octave, about 23 times a second, for music up to 50 dB below the loudest. Static that is left does not count.

Measured on the 30 test files (24 with static, 6 clean, 10 seconds each), except for bass, cleaner guitars and unusual amps. The file networks ran in Python and knew the loudness of the whole file. The live networks ran in the C++ engine of the plugin, and in Python for the other music. All test music is artificial, and nobody has listened to the results yet. More results are in the [README](README.md).
