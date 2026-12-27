# de_staticer

Remove static tones and resonances from audio without hurting the music.

**Status:** five methods are written in Python and compared on the same test audio. The best ones now remove most of the static and end up closer to the clean audio than doing nothing. Still missing: listening tests and real amp recordings. To continue on another PC, go to [Continue on another PC](#continue-on-another-pc). There is a first VST3 plugin, see [The plugin](#the-plugin).

## The problem

Some audio, such as the output of VST guitar amps, has narrow frequencies that ring or whistle. The notes move, but these frequencies stay in the same place. That is why they sound "static".

They can be much quieter than the music and still disturb. They are hard to remove because the notes sometimes run into them. If you cut the whole frequency area, you also cut useful sound.

"Static" can mean two different things, and each needs a different fix:

| Type | What happens | Best kind of fix |
|---|---|---|
| **Added tone** | A whine, often with harmonics, sits on top of the music. Its level is constant, or it follows the loudness of the music. | Estimate the tone and subtract it. |
| **Resonance** | The amp or cabinet boosts a narrow frequency. It is loud only when the notes excite it. | Turn that frequency down by the same amount it was boosted. |

Our main idea is to use **time**: the harmonics of a note move when the note changes. A static problem does not.

## Results so far

Averages over 24 test files with a problem. "Harm to clean music" comes from 6 more files with nothing to fix.

<!-- results:start -->
| Method | Static removed (%) | Music lost (dB) | Error (dB) | Harm to clean music (dB) | Time for 10 s of audio | Near real time? |
|---|---|---|---|---|---|---|
| Do nothing | 0 | 0.4 | -19.0 | none | - | - |
| Deep static EQ, told the exact frequencies | 80 | 6.8 | -12.7 | none | 0.10 s | Yes, no delay |
| Still peaks (method 1) | 46 | 0.3 | -23.7 | -87.2 | 2.18 s | Partly: the cuts have no delay, but it must listen to the music first |
| EEMD, remove the still layer | 1 | 1.8 | -12.3 | -39.8 | 57 s | No, 6x too slow |
| EEMD, wow and flutter on the still layer | -7 | 1.1 | -10.9 | -39.8 | 57 s | No, 6x too slow |
| Simple neural network | 57 | 1.5 | -18.9 | -25.8 | 0.44 s | Yes, about 43 ms delay |
| Elaborate neural network | 69 | 1.4 | -23.9 | -43.3 | 0.79 s | Yes, about 43 ms delay |
| Still peaks, then the elaborate network | 76 | 1.0 | -23.6 | -39.0 | 2.86 s | Partly, like still peaks, plus the delay of the network |

Static removed (%) / error (dB) for each kind of problem:

| Method | steady | following | resonance | mixed |
|---|---|---|---|---|
| Do nothing | 0 / -26.5 | 0 / -24.7 | 0 / -9.9 | 0 / -14.9 |
| Deep static EQ, told the exact frequencies | 89 / -12.0 | 91 / -11.4 | 57 / -17.3 | 82 / -10.2 |
| Still peaks (method 1) | 61 / -38.7 | 33 / -25.4 | 25 / -12.6 | 63 / -18.1 |
| EEMD, remove the still layer | 2 / -12.8 | -4 / -15.5 | -0 / -9.6 | 5 / -11.2 |
| EEMD, wow and flutter on the still layer | -10 / -10.2 | -8 / -14.8 | -0 / -9.6 | -9 / -8.9 |
| Simple neural network | 73 / -24.3 | 55 / -22.1 | 29 / -12.6 | 70 / -16.4 |
| Elaborate neural network | 74 / -29.6 | 68 / -28.9 | 60 / -17.5 | 75 / -19.4 |
| Still peaks, then the elaborate network | 81 / -29.2 | 71 / -26.7 | 64 / -18.6 | 85 / -19.9 |
<!-- results:end -->

How to read the table:

- **Static removed:** how much of the problem can no longer be heard above the music. Higher is better.
- **Music lost:** how much the music was turned down at the frequencies of the problem. Lower is better.
- **Error:** everything that differs from the clean audio. Lower is better. If it is higher than for "Do nothing", the method did more harm than good.
- **Time:** on one core of an Intel Xeon Silver 4216 processor.

**Please note**

- Both networks were trained on a graphics card (RTX 4090): the simple one for 12 minutes, the elaborate one for 25 minutes.
- We chose the networks on 30 other pieces of music, not on these test files.
- Nobody has listened to the results yet.

## What we learnt

**The problem and the test**

- The first test audio was too easy. The peak method looked very good on it, and much weaker on realistic audio with slides, vibrato, room sound and quiet tones with harmonics.
- One number is not enough. A method can remove 100% of the static by deleting the music too. Always read the three numbers together.

**Static EQ**

- Even an EQ that is told every exact frequency loses a lot of music, because notes run into the cuts. It ends up further from the clean audio than doing nothing.

**Method 1, still peaks**

- It ends up closer to the clean audio than doing nothing, and it hardly touches clean music. No other method is as gentle.
- It is best at constant tones, because it can subtract them without cutting the notes. It is weaker at tones that follow the loudness, and weakest at resonances.
- It is careful: when it is not sure, it does nothing. So it misses about half of the static.
- One long note is a trap. All its harmonics are "always there" too. The method now checks first if the notes really move.
- Two clues must agree before it cuts a resonance: the harmonics of several notes, and the background between them.

**Neural networks**

- The elaborate network removes 69% of the static, works on every kind of problem, and has about the same error as method 1. It still changes clean music a little (-43 dB).
- The simple network removes 57%, but its error is only as good as doing nothing. It is weak at resonances.
- Method 1 first and then the elaborate network removes the most (76%), with about the same error.
- What we reward in training matters a lot. The first recipe hardly noticed small changes of loud music. Now every change of the music is punished a little (`--harm 0.05` in `train.py`). On the 30 other pieces, with about equal training time, harm to clean music fell from -22.5 to -37.1 dB, and the static removed from 70 to 64%. Longer training won that back.
- Too much punishment does not work. A first version, without the square root, taught the elaborate network to do almost nothing.
- More clean examples (`--clean-share 0.2`) gave slightly less harm (-39.7 dB), but also removed less static (59%).
- Both are fast enough for real time, with about 43 ms of delay. That is fine for mixing, but a lot for playing live.
- Longer training helps: 10 times more steps improved every number of the elaborate network. At the end it was hardly improving any more.
- They were trained on the same kind of artificial sound as the test, though never on the same music. On real recordings they may do worse.

**EEMD**

- Each layer is about one octave wide (around 4900, 2200, 1200, 610 Hz and so on). A whine and the notes around it land in the same layer. Our check shows that even 1000 Hz and 1150 Hz stay together.
- So removing a layer also removes music, and the static stays. On all 24 test files with a problem:
  - Removing the layer: 1% of the static removed, error -12.3 dB. Doing nothing has -19.0 dB.
  - Wow and flutter on the layer: the static got 7% *worse*, error -10.9 dB.
- These numbers give no reason to continue with EEMD.
- It is slow: about 57 seconds for 10 seconds of audio, 6 times too slow for real time.
- There is an [online EMD](https://sigport.org/documents/online-empirical-mode-decomposition), but we have not found a ready real-time EEMD.

## Continue on another PC

You need Git and Python 3.10 to 3.13 on Windows or Linux. (On a Mac, change `torch==2.9.1+cpu` to `torch==2.9.1` in `requirements.txt`.)

**1. Get the code and install**

```
git clone https://github.com/kgapost/de_staticer.git
cd de_staticer
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Linux or Mac, the fourth line is `source .venv/bin/activate`.

With an NVIDIA graphics card, training is much faster. Install this version of PyTorch after the last line:

```
python -m pip install --force-reinstall --no-deps torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

**2. Make the audio** (it is not on GitHub, but it will be exactly the same kind of audio)

```
python make_test_audio.py
python train.py data
```

The second command took 9 minutes on a laptop and 3 minutes on a PC with 32 threads. It needs 1.5 GB of disk space.

**3. Train the networks** (only if you want to change them)

```
python train.py simple --minutes 12
python train.py elaborate --minutes 25
```

Each training starts from zero and **replaces** the saved network in `models/`. To keep the old one, add `--out other_folder/name.pt`. The saved networks are fully trained. These times are for a fast graphics card, which `train.py` uses by itself. Without one, the elaborate network needs many hours for the same result.

**4. Compare everything and write the table in this README**

```
python compare.py
```

EEMD makes this slow. To run only some methods, name them, for example `python compare.py simple elaborate combined`. The other rows are kept if `results/scores.json` is there; otherwise the table shows only the methods that were run on that PC.

**5. Check that everything works** (a few minutes)

```
python -m unittest
```

**Good next steps**

1. Listen to the files in `results/`. Numbers do not replace ears. Compare `still_peaks`, `elaborate` and `combined`.
2. Test on real amp recordings and against soothe. All training sound is artificial, so this is the biggest open question.
3. Improve resonances, the weakest point of every method.
4. Train with more music (`EXAMPLES` in `train.py`) or a bigger network. Longer training alone will not help much more.
5. Let a network only *find* the static and let method 1 remove it. Running one after the other already helps.
6. Try the plugin in a DAW, and build it for Windows and Mac.

## The methods

| File | Method |
|---|---|
| `still_peaks.py` | **Method 1.** Finds tones that are always there and subtracts them. Finds frequencies that are too loud under many different notes and applies the opposite EQ. |
| `eemd.py` | **EEMD.** Splits the audio into layers from fast to slow, and finds the layer with the most constant frequency. Then it removes that layer, or makes it less static with wow and flutter. |
| `neural.py`, `train.py` | **Simple network.** Chooses a volume for every moment and frequency. It sees 0.15 s of the past and a slow average. |
| | **Elaborate network.** Has a memory for every frequency, so it can learn what "always there" means. It can also subtract tones. |

Both networks have about 25,700 numbers to learn, which is very small.

## The plugin

`plugin/` has a VST3 plugin that applies the live network, in mono or stereo. This is the elaborate network, trained further for live use. The only control is bypass. To build it you need CMake and a C++ compiler (JUCE 9.0.7 is downloaded by itself):

```
cmake -S plugin -B plugin/build
cmake --build plugin/build --config Release
```

The plugin is then in `plugin/build/DeStaticer_artefacts/Release/VST3/`. After a new training, first run `python plugin/export_weights.py`.

- The project must run at 48 kHz. At other rates the sound passes through unchanged, and the window says so.
- The delay is 64 ms. The DAW is told about it. It is too much for playing live.
- It uses about 7% of one processor core per channel (Intel Xeon Silver 4216).
- The C++ network gives the same sound as Python (difference -118 dB). Check it with `python plugin/check_engine.py plugin/build/try_engine`.

A live plugin cannot know the loudness of the whole file, so it follows the loudness. The elaborate network could not handle that well, and it got confused when the music changed. So we trained it for another 45 minutes on clips of 24 seconds, in which the music often changes and the volume follows the loudness. On the 30 test files:

| | Static removed (%) | Error (dB) | Harm to clean music (dB) |
|---|---|---|---|
| Do nothing | 0 | -19.0 | none |
| Elaborate network, first 10 seconds | 63 | -20.4 | -28.5 |
| **Live network, first 10 seconds** | 66 | -22.1 | -34.0 |
| Elaborate network, 10 minutes, other music every 10 seconds | 37 to 40 | -14.7 to -11.7 | -16.2 to -12.2 |
| **Live network, 10 minutes, other music every 10 seconds** | 64 | -22.0 | -34.1 |

If the same music continues, the live network hardly gets weaker: 78% removed after 10 seconds and 77% after 2 minutes, on 30 other pieces.

To train it again:

```
python train.py live-data
python train.py live --minutes 45
python plugin/export_weights.py
```

The first command needs 3.8 GB of disk space and took 14 minutes on a PC with 32 threads. The training needs 14 GB of memory on the graphics card, and it starts from the elaborate network in `models/`.

It was only built and tested on Linux, in a small test program, not in a DAW. JUCE has its own licence (AGPL or commercial), which matters if you share the plugin.

## The test audio

`make_test_audio.py` makes 6 pieces of music: 2 riffs, 2 chord pieces and 2 leads with slides, bends and vibrato. They go through a random amp, speaker and room. Each piece has 5 versions:

| Version | What was added |
|---|---|
| `clean` | Nothing. A good method leaves it alone. |
| `steady` | 1 to 3 static tones with constant level |
| `following` | 1 to 3 static tones that follow the loudness of the music |
| `resonance` | 1 to 3 narrow resonances |
| `mixed` | One of each |

- A tone can have up to 5 extra harmonics.
- Each tone is 20 to 40 dB quieter than the music.
- Every tone is tuned to a note of the piece, so harmonics of the music are on top of it 5 to 80% of the time.

`test_audio/answers.json` lists exactly what was added.

## Use it on your own files

**Windows:** install [Python](https://www.python.org/downloads/) (3.10 to 3.13, 64-bit), then double-click `setup.bat`. It creates the virtual environment `.venv` and installs everything. Then, in a command prompt in this folder:

```
.venv\Scripts\python clean.py my_song.wav
.venv\Scripts\python clean.py my_folder -o my_results
.venv\Scripts\python clean.py my_song.wav -m still_peaks
```

**Linux or Mac:** install as described in [Continue on another PC](#continue-on-another-pc), then use `python clean.py my_song.wav`.

- The results go to the folder `cleaned`, or the one after `-o`. A file with the same name in that folder is replaced. The originals are never changed.
- `-m` chooses the method: `combined` (the default, removes the most), `live`, `elaborate`, `still_peaks` (the gentlest) or `simple`.
- Use `-m live` if the static changes within a file, for example when several recordings or amp settings are joined. It is `combined` with the live network. In 2-minute files with other music and static every 10 seconds, it removed 69% instead of 57% (error -23.1 instead of -21.2 dB, on 30 validation pieces). If the static stays the same, `combined` is slightly better: the error is about 0.6 dB lower, and it does less harm to clean music.
- WAV files with any sample rate work, and stereo stays stereo. The result is a 32-bit float WAV file.
- Long files are cleaned in pieces of 5 seconds, because the network gets weaker in long audio.

To score another tool, such as a plugin in a DAW, process the files in `test_audio/` and save them in another folder **with the same file names**, at 48 kHz. Then run `python measure.py that_folder/`.

## Known limits

- All sound is made by code. We still need real amp recordings.
- Method 1 reads the whole file first. Its cuts have no delay, but finding the static needs several seconds of music with different notes.
- Method 1 does not look for resonances below 500 Hz, and it expects tones that never change their pitch.
- A resonance *before* the distortion is not in this test. The distortion spreads it over many frequencies, so a cut cannot repair it.
