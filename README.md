# de_staticer

Remove static tones and resonances from audio without hurting the music.

**Status:** four methods are written in Python and can be compared on the same test audio. Two things are unfinished: **EEMD was only tried on one file**, and the **simple neural network needs a full training**. To continue on another PC, go to [Continue on another PC](#continue-on-another-pc). There is no VST code yet.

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
| Deep static EQ, told the exact frequencies | 80 | 6.8 | -12.7 | none | 0.18 s | Yes, no delay |
| Still peaks (method 1) | 46 | 0.3 | -23.7 | -87.2 | 2.93 s | Partly: the cuts have no delay, but it must listen to the music first |
| Simple neural network | 34 | 1.3 | -15.2 | -19.9 | 0.19 s | Yes, about 43 ms delay |
| Elaborate neural network | 57 | 2.4 | -13.2 | -14.9 | 0.56 s | Yes, about 43 ms delay |

Static removed (%) / error (dB) for each kind of problem:

| Method | steady | following | resonance | mixed |
|---|---|---|---|---|
| Do nothing | 0 / -26.5 | 0 / -24.7 | 0 / -9.9 | 0 / -14.9 |
| Deep static EQ, told the exact frequencies | 89 / -12.0 | 91 / -11.4 | 57 / -17.3 | 82 / -10.2 |
| Still peaks (method 1) | 61 / -38.7 | 33 / -25.4 | 25 / -12.6 | 63 / -18.1 |
| Simple neural network | 42 / -18.5 | 35 / -18.5 | 14 / -10.2 | 44 / -13.7 |
| Elaborate neural network | 64 / -14.4 | 52 / -14.2 | 46 / -11.6 | 64 / -12.7 |
<!-- results:end -->

How to read the table:

- **Static removed:** how much of the problem can no longer be heard above the music. Higher is better.
- **Music lost:** how much the music was turned down at the frequencies of the problem. Lower is better.
- **Error:** everything that differs from the clean audio. Lower is better. If it is higher than for "Do nothing", the method did more harm than good.
- **Time:** on one core of a laptop processor (Intel i7-10510U).

**Please note**

- The **simple network** in this table was trained for only 1 minute, because we stopped the training. Do not judge it yet.
- The **elaborate network** had its full 50 minutes.
- **EEMD** is missing. It was only tried on one file (see below), not on the whole test.

## What we learnt

**The problem and the test**

- The first test audio was too easy. The peak method looked very good on it, and much weaker on realistic audio with slides, vibrato, room sound and quiet tones with harmonics.
- One number is not enough. A method can remove 100% of the static by deleting the music too. Always read the three numbers together.

**Static EQ**

- Even an EQ that is told every exact frequency loses a lot of music, because notes run into the cuts. It ends up further from the clean audio than doing nothing.

**Method 1, still peaks**

- So far it is the only method that ends up closer to the clean audio than doing nothing, and it hardly touches clean music.
- It is best at constant tones, because it can subtract them without cutting the notes. It is weaker at tones that follow the loudness, and weakest at resonances.
- It is careful: when it is not sure, it does nothing. So it misses about half of the static.
- One long note is a trap. All its harmonics are "always there" too. The method now checks first if the notes really move.
- Two clues must agree before it cuts a resonance: the harmonics of several notes, and the background between them.

**Neural networks**

- The elaborate network removes the most static of all the real methods, and works on every kind of problem. But it also changes the music, even when there is nothing to fix.
- What we reward in training matters a lot. With 10 times more weight on the static, the simple network removed 39 to 66% after 12 minutes, but damaged the music (error about -13 dB on other music). The weight is now 4 times. It is the line `weight = 1 + 3 * ...` in `train.py`.
- Both are fast enough for real time, with about 43 ms of delay. That is fine for mixing, but a lot for playing live.
- The elaborate network was still improving slowly when its time was up (0.0337 at the start, 0.0168 at the end).
- They were trained on the same kind of artificial sound as the test, though never on the same music. On real recordings they may do worse.

**EEMD**

- Each layer is about one octave wide (around 4900, 2200, 1200, 610 Hz and so on). A whine and the notes around it land in the same layer. Our check shows that even 1000 Hz and 1150 Hz stay together.
- So removing a layer also removes a lot of music. We tried it on one file (`lead1_steady`), where doing nothing has an error of -20.6 dB:
  - Removing the layer: 0% of the static removed, 6.0 dB of music lost, error -11.3 dB.
  - Wow and flutter on the layer: the static got 15% *worse*, 3.1 dB of music lost, error -8.4 dB.
- One file is not proof, but it fits what we expected.
- It is slow: about 137 seconds for 10 seconds of audio (measured with two running at once). That is about 14 times too slow for real time.
- There is an [online EMD](https://sigport.org/documents/online-empirical-mode-decomposition), but we have not found a ready real-time EEMD.

## Continue on another PC

You need Git and Python 3.11 on Windows or Linux. (On a Mac, change `torch==2.9.1+cpu` to `torch==2.9.1` in `requirements.txt`.) The times are from our laptop. A stronger PC will be faster.

**1. Get the code and install**

```
git clone -b compare-methods https://github.com/kgapost/de_staticer.git
cd de_staticer
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Linux or Mac, the fourth line is `source .venv/bin/activate`.

**2. Make the audio** (it is not on GitHub, but it will be exactly the same kind of audio)

```
python make_test_audio.py
python train.py data
```

The second command took about 9 minutes and needs 1.5 GB of disk space.

**3. Train the networks**

```
python train.py simple --minutes 12
python train.py elaborate --minutes 50
```

Each training starts from zero and **replaces** the saved network in `models/`. The simple one must be trained again. The elaborate one is already usable, so train it only if you can give it more time than 50 minutes.

**4. Compare everything and write the table in this README**

```
python compare.py
```

EEMD makes this slow: up to an hour on our laptop (an estimate). To run only some methods, name them, for example `python compare.py simple elaborate`. The table only shows methods that were run on that PC.

**5. Check that everything works** (a few minutes)

```
python -m unittest
```

**Good next steps**

1. Finish steps 3 and 4, so the table is complete.
2. Listen to the files in `results/`. Numbers do not replace ears.
3. Train the elaborate network for longer, with more music (`EXAMPLES` in `train.py`). It uses only the processor. Using a graphics card would need a small change in `train.py`.
4. Reduce the harm to clean music: use more clean examples in training, or let a network only *find* the static and let method 1 remove it. This may combine the strengths of both.
5. Test on real amp recordings and against soothe.
6. Only then write a real-time plugin.

## The methods

| File | Method |
|---|---|
| `still_peaks.py` | **Method 1.** Finds tones that are always there and subtracts them. Finds frequencies that are too loud under many different notes and applies the opposite EQ. |
| `eemd.py` | **EEMD.** Splits the audio into layers from fast to slow, and finds the layer with the most constant frequency. Then it removes that layer, or makes it less static with wow and flutter. |
| `neural.py`, `train.py` | **Simple network.** Chooses a volume for every moment and frequency. It sees 0.15 s of the past and a slow average. |
| | **Elaborate network.** Has a memory for every frequency, so it can learn what "always there" means. It can also subtract tones. |

Both networks have about 25,700 numbers to learn, which is very small.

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

```
python still_peaks.py my_audio/ my_output/
```

The output is mono for now.

To score another tool, such as a plugin in a DAW, process the files in `test_audio/` and save them in another folder **with the same file names**, at 48 kHz. Then run `python measure.py that_folder/`.

## Known limits

- All sound is made by code. We still need real amp recordings.
- Method 1 reads the whole file first. Its cuts have no delay, but finding the static needs several seconds of music with different notes.
- Method 1 does not look for resonances below 500 Hz, and it expects tones that never change their pitch.
- A resonance *before* the distortion is not in this test. The distortion spreads it over many frequencies, so a cut cannot repair it.
