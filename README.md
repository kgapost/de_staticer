# de_staticer

Remove static tones and resonances from audio without hurting the music.

**Status:** several methods are written in Python and compared on the same test audio. The best ones now remove most of the static and end up closer to the clean audio than doing nothing. Still missing: listening tests and real amp recordings. To continue on another PC, go to [Continue on another PC](#continue-on-another-pc). There is also a VST3 plugin, see [The plugin](#the-plugin).

**Are you here to build the plugin on Windows?** Go straight to the [handout](#handout-build-the-plugin-on-windows).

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
| Deep static EQ, told the exact frequencies | 80 | 6.8 | -12.7 | none | 0.11 s | Yes, no delay |
| Still peaks (method 1) | 46 | 0.3 | -23.7 | -87.2 | 2.24 s | Partly: the cuts have no delay, but it must listen to the music first |
| EEMD, remove the still layer | 1 | 1.8 | -12.3 | -39.8 | 57 s | No, 6x too slow |
| EEMD, wow and flutter on the still layer | -7 | 1.1 | -10.9 | -39.8 | 57 s | No, 6x too slow |
| Elaborate neural network | 65 | 1.4 | -23.1 | -41.3 | 2.01 s | Yes, about 43 ms delay |
| Still peaks, then the elaborate network | 72 | 0.8 | -23.7 | -36.4 | 4.20 s | Partly, like still peaks, plus the delay of the network |
| Still peaks, then the gentle network | 60 | 0.4 | -23.9 | -56.1 | 4.23 s | Partly, like still peaks, plus the delay of the network |
| Gentler neural network | 35 | 0.4 | -20.8 | -68.2 | 1.77 s | Yes, about 43 ms delay |

Static removed (%) / error (dB) for each kind of problem:

| Method | steady | following | resonance | mixed |
|---|---|---|---|---|
| Do nothing | 0 / -26.5 | 0 / -24.7 | 0 / -9.9 | 0 / -14.9 |
| Deep static EQ, told the exact frequencies | 89 / -12.0 | 91 / -11.4 | 57 / -17.3 | 82 / -10.2 |
| Still peaks (method 1) | 61 / -38.7 | 34 / -25.4 | 25 / -12.6 | 63 / -18.1 |
| EEMD, remove the still layer | 2 / -12.8 | -4 / -15.5 | -0 / -9.6 | 5 / -11.2 |
| EEMD, wow and flutter on the still layer | -10 / -10.2 | -8 / -14.8 | -0 / -9.6 | -9 / -8.9 |
| Elaborate neural network | 65 / -29.9 | 66 / -27.9 | 57 / -15.8 | 71 / -18.9 |
| Still peaks, then the elaborate network | 77 / -31.2 | 69 / -26.1 | 59 / -17.3 | 83 / -20.1 |
| Still peaks, then the gentle network | 72 / -37.3 | 62 / -27.1 | 31 / -12.9 | 74 / -18.5 |
| Gentler neural network | 44 / -29.1 | 39 / -26.9 | 13 / -10.9 | 43 / -16.1 |
<!-- results:end -->

All six networks side by side, with the ones of the plugin: [comp.md](comp.md).

How to read the table:

- **Static removed:** how much of the problem can no longer be heard above the music. Higher is better.
- **Music lost:** how much the music was turned down at the frequencies of the problem. Lower is better.
- **Error:** everything that differs from the clean audio. Lower is better. If it is higher than for "Do nothing", the method did more harm than good.
- **Time:** on one core of an Intel Xeon Silver 4216 processor.

**Please note**

- The networks were trained on a graphics card (RTX 4090) in several rounds, about 2 hours each for the elaborate and the gentle one.
- We chose the networks on 30 other pieces of music, not on these test files.
- Nobody has listened to the results yet.

## What we learnt

**The problem and the test**

- The first test audio was too easy. The peak method looked very good on it, and much weaker on realistic audio with slides, vibrato, room sound and quiet tones with harmonics.
- One number is not enough. A method can remove 100% of the static by deleting the music too. Always read the three numbers together.

**Static EQ**

- Even an EQ that is told every exact frequency loses a lot of music, because notes run into the cuts. It ends up further from the clean audio than doing nothing.

**Method 1, still peaks**

- It ends up closer to the clean audio than doing nothing, and it hardly touches clean music. On average no other method is as gentle, but its rare mistakes are large.
- It is best at constant tones, because it can subtract them without cutting the notes. It is weaker at tones that follow the loudness, and weakest at resonances.
- It is careful: when it is not sure, it does nothing. So it misses about half of the static.
- One long note is a trap. All its harmonics are "always there" too. The method now checks first if the notes really move.
- Two clues must agree before it cuts a resonance: the harmonics of several notes, and the background between them.

**Neural networks**

- The elaborate network removes 65% of the static, works on every kind of problem, and has about the same error as method 1. It still changes clean music a little (-41 dB).
- **A simpler network** was tried first and is no longer in the repo. It had a few small filters and no memory: it chose a volume for every moment and frequency from 0.15 s of the past and a slow average. It removed 57% of the static, but its error (-19.0 dB) was only as good as doing nothing, it harmed clean music more (-26.4 dB), and it was weak at resonances (29%). Longer and harder training did not help. The last version with it is commit `df461d1`.
- Method 1 first and then the elaborate network removes the most (72%), with about the same error.
- What we reward in training matters a lot. The first recipe hardly noticed small changes of loud music. Now every change of the music is punished a little (`--harm 0.05` in `train.py`). On the 30 other pieces, with about equal training time, harm to clean music fell from -22.5 to -37.1 dB, and the static removed from 70 to 64%. Longer training won that back.
- **The gentle network** protects the music much better. Its training punishes damage to the music, but hardly punishes static that is left over (`damage` in `train.py`). It removes less static (60 instead of 72%), but harm to clean music falls from -36.4 to -56.1 dB, and the error is the lowest of all methods. It is careful with resonances and removes only a third of them.
- The strength of this protection (`--protect`) decides the balance. After 12 minutes of training, on the 30 other pieces, 0.2 removed 73%, 0.6 removed 67% and 2 removed 63%. We chose 0.6. Mixing half of the original back in is much worse: 29% removed, with more damage to the music.
- **The gentler network** continues from the gentle one. Its training also punishes every change of the music above 0.7 dB, in every third of an octave (`too_much` in `train.py`), so the goal is to stay below 1 dB. It almost always does, but this is not a guarantee. On the test files, for music up to 50 dB below the loudest:

  | Method | Changed by more than 1 dB, clean music | Changed by more than 1 dB, with static | Largest change, clean / with static |
  |---|---|---|---|
  | Still peaks | 0.89% of moments | 1.67% | 16.5 / 26.5 dB |
  | `combined` | 2.35% | 3.75% | 16.6 / 19.8 dB |
  | `gentle` | 1.14% | 1.98% | 16.5 / 25.7 dB |
  | `gentler` | 0.00% | 0.20% | 0.4 / 12.7 dB |

- The gentler network runs without method 1, because method 1 breaks the 1 dB goal by itself. On 24 validation pieces, method 1 first gave 60 instead of 36% removed, but 1.20 instead of 0.17% of moments changed by more than 1 dB.
- A real guarantee needs a hard limit on the output, and that removes almost nothing: with 1 dB, the gentle network fell from 49 to 5% removed. A whine 10 dB louder than the music cannot go away with a change of 1 dB.
- Longer and harder training audio (`hard_audio.py`) made the networks more robust, mostly for kinds of static that are not in the test files above. On those test files, `combined` now removes a little less than before (72 instead of 76%), with about the same harm to clean music and a slightly better error.
- The networks remove many tones and resonances at once. With 1, 2, 4 and 8 of them in one file, `combined` removed 76, 78, 81 and 83% (12 files each).
- Applying a network twice is not worth it. `combined` went from 81 to 83% removed, but the error got worse (-25.9 to -24.5 dB), and so did harm to clean music (-35.1 to -30.9 dB).
- **Tones, bands and noise** need separate numbers. The last training added noise, wide bands, subtle static and tones from 25 Hz to 20 kHz, and the networks now work up to 20 kHz instead of 9. Static removed (%), before and after, on 24 new files of each kind:

  | Kind of static | `combined` | `combined`, subtle static | `gentle` | `gentle`, subtle static |
  |---|---|---|---|---|
  | Tones, 25 to 150 Hz | 54 to 57 | 42 to 44 | 42 to 43 | 39 to 36 |
  | Tones, 150 Hz to 9 kHz | 79 to 78 | 75 to 78 | 74 to 74 | 70 to 71 |
  | Tones, 9 to 20 kHz | 0 to 95 | 0 to 98 | 0 to 92 | 0 to 96 |
  | Narrow bands | 54 to 53 | 23 to 21 | 31 to 32 | 9 to 9 |
  | Wide bands | 35 to 37 | 12 to 15 | 13 to 13 | 2 to 3 |
  | Noise | 12 to 60 | 35 to 52 | 5 to 55 | 23 to 38 |

- More training audio did not help with bands. A boosted band looks like the normal colour of an amp, so the networks stay careful.
- Subtle static is a trap: with `combined`, the damage to the music is larger than the static it removes. `gentle` does much better there (about -51 instead of -39 dB error for subtle tones in the middle), but only for tones above 9 kHz does the error end up lower than before cleaning.
- **Pauses** need their own rule. The networks learn what is "always there" from the last seconds. In a long pause they forgot the static, got used to the quiet, and then even cut the music. Method 1 found almost nothing, because a tone that stops in the pauses is not always there. Now:
  - Sound 30 dB quieter than the music for more than 0.25 seconds is a pause. It is cleaned, but the networks go back to what they knew before it. The limit can be changed (`--pause`, or "Pause threshold" in the plugin).
  - In complete silence nothing is changed or learnt.
  - Method 1 leaves out pauses 50 dB quieter than the music.
  - Noise before the first note is forgotten when the music starts (plugin).
- Before and after, on 4 riffs with 2 seconds of music and 4 seconds of pause, again and again. The static stops in the pauses. Static removed (%) in the first half second after a pause / harm to clean music (dB):

  | | No pauses | Silent pauses | Pauses with a little noise |
  |---|---|---|---|
  | `combined`, before | 72 / -42 | 7 / -41 | 37 / -21 |
  | `combined`, now | 72 / -42 | 67 / -39 | 65 / -39 |
  | Plugin, Normal, before | 61 / -48 | 59 / -45 | 35 / -25 |
  | Plugin, Normal, now | 61 / -47 | 60 / -44 | 60 / -47 |
  | Plugin, Gentle, before | 46 / -64 | 45 / -60 | 22 / -28 |
  | Plugin, Gentle, now | 47 / -63 | 45 / -62 | 44 / -63 |

- With 6 seconds of noise before the music, harm to clean music in the plugin (Normal) fell from -33 to -46 dB.
- Two simpler rules were worse. Leaving out everything below -20 dB lost a lot also without pauses (64 to 51%), because the ends of the notes are that quiet too. Learning nothing from short gaps either lost the best moments to hear a whine that goes on.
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

## Handout: build the plugin on Windows

This part is for the next Claude (or person), who builds the VST3 plugin on a Windows PC. You do not need a graphics card, the training audio or any training: the trained networks are in the repo.

**Where things stand**

- The plugin is finished and works on Linux, in a small test program that loads it like a DAW.
- It has **never** been compiled with Visual Studio, and never been opened in a real DAW. `setup.bat` has never run on Windows either. Finding out is your job.
- On 28 December 2026 this version was built on Linux with the build commands below (without `-A x64`), and passed the check in step 4.

**Your goal:** a `De-Staticer.vst3` for 64-bit Windows that passes steps 4 and 5 and works in the user's DAW.

All commands are for PowerShell, in the folder of the repo.

### Step 1: install the tools

You need Git, CMake 3.22 or newer, 64-bit Python 3.10 to 3.13, and Visual Studio 2022 (or its Build Tools) with the C++ tools. Check first what is already there. The rest can be installed like this. Ask the user first; Windows will ask for administrator rights.

```
winget install Git.Git
winget install Kitware.CMake
winget install Python.Python.3.12
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Open a new terminal afterwards, or the new programs are not found.

### Step 2: get the code

Use a short folder. JUCE has long file names, and Windows often stops at 260 characters.

```
mkdir C:\dev
cd C:\dev
git clone https://github.com/kgapost/de_staticer.git
cd de_staticer
```

### Step 3: build

```
cmake -S plugin -B plugin/build -A x64 -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
cmake --build plugin/build --config Release --parallel
```

- The first command downloads JUCE 9.0.7 from GitHub. On Linux each command took about 1.5 minutes, and the build folder needs about 350 MB.
- `MultiThreaded` puts the Microsoft C++ runtime into the plugin. Without it, the plugin does not load on PCs that do not have that runtime.
- Always build `Release`. A `Debug` build is probably too slow for real time.
- Without internet access for CMake, download JUCE 9.0.7 yourself and add `-DJUCE_FOLDER=C:/dev/JUCE`.

You should then have:

| What | Where |
|---|---|
| The plugin (a **folder**, keep it whole) | `plugin\build\DeStaticer_artefacts\Release\VST3\De-Staticer.vst3` |
| The program for step 4 | `plugin\build\Release\try_engine.exe` |

### Step 4: check the sound of the engine

This compares the C++ engine with the Python network. It takes a few minutes.

```
cmd /c "setup.bat < nul"
.venv\Scripts\python make_test_audio.py
.venv\Scripts\python plugin\check_engine.py plugin\build\Release\try_engine.exe
```

`setup.bat` installs Python packages in `.venv` and must end with "Ready." (`< nul` skips its "press any key"). If it fails, repair it, because users need it too.

| Line in the output | On Linux | Must be |
|---|---|---|
| 1. Difference between C++ and Python | -121 dB | below -80 dB |
| 2. C++, follows the loudness | 60% removed, error -23.2, harm -43.1 | about the same |
| 3. Minutes 5 to 10 | 59% removed, error -22.0, harm -41.7 | about the same |
| 3. Load for one channel | 14% on average | clearly below 50%, because stereo needs twice as much |
| 4. At 96 kHz: difference from 48 kHz | -77 dB | below -60 dB |
| 4. Change above 20 kHz | -121 dB | below -70 dB |

The script stops with an error if a difference in line 1 or 4 is too large. The load depends on the processor and is not checked by the script: look at it yourself. This step tests only the engine, not the plugin around it.

### Step 5: check the plugin

1. **It must not need the Microsoft runtime.** In a "Developer PowerShell for VS 2022", run the line below. `VCRUNTIME140.dll` and `MSVCP140.dll` must not be in the list.

   ```
   dumpbin /dependents plugin\build\DeStaticer_artefacts\Release\VST3\De-Staticer.vst3\Contents\x86_64-win\De-Staticer.vst3
   ```

2. **Run [pluginval](https://github.com/Tracktion/pluginval/releases)**, a free program that tests plugins like a strict DAW. We have not used it on this plugin yet, so it may find something new. Unpack it in `C:\dev`. Only a 0 at the end is good; the details are in `pluginval.log`.

   ```
   $p = Start-Process -Wait -PassThru C:\dev\pluginval.exe -RedirectStandardOutput C:\dev\pluginval.log '--strictness-level 5 C:\dev\de_staticer\plugin\build\DeStaticer_artefacts\Release\VST3\De-Staticer.vst3'
   $p.ExitCode
   ```

### Step 6: install it and try it in the DAW

Copy the whole folder `De-Staticer.vst3` to `C:\Program Files\Common Files\VST3` (needs administrator rights, and the DAW must be closed). Then let the DAW search for new plugins. It is listed as "De-Staticer" by "de_staticer".

You probably cannot do this part alone. Ask the user to do it with you:

- [ ] The plugin is found, its window opens, and it says "Working. Delay: 64 ms" in a project at 48 kHz.
- [ ] At 96 kHz it works too. At 44.1 kHz it says "Not working: set the project to 48 or 96 kHz", and the sound passes through unchanged. That is intended.
- [ ] The DAW corrects the delay: a track with the plugin stays in time with the other tracks, also with Bypass on.
- [ ] Mode, Strength, Mix, Pause threshold, Bypass and Listen to removed work without clicks. A change of Mode is heard only after about 2 seconds. That is intended.
- [ ] After saving and opening the project, all settings are back, except Listen to removed. It is always off, so nobody renders with it by accident.
- [ ] It works on a mono and on a stereo track.

**Mode has three choices since 29 December 2026** (Normal, Gentle, Gentler). Older projects open with the same mode. If a project *automates* Mode, check it: many DAWs store the position in the list, so "Gentle" can become "Gentler".

**Measure it in the DAW.** Put these three files from `test_audio\` in a 48 kHz project, with the plugin at Strength 100%, Mix 100% and Pause threshold -30 dB. Render each file on its own from its start, as a 32-bit float WAV at 48 kHz, with the same file name, into an empty folder. Then run `.venv\Scripts\python measure.py that_folder`. Expected:

| File | Normal: removed / error | Gentle: removed / error | Gentler: removed / error |
|---|---|---|---|
| `riff1_steady.wav` | 56% / -39.1 dB | 45% / -40.0 dB | 28% / -39.6 dB |
| `lead1_mixed.wav` | 67% / -23.1 dB | 61% / -21.3 dB | 51% / -20.7 dB |
| `chords2_clean.wav` | - / -44.3 dB | - / -58.1 dB | - / -70.1 dB |

Small differences are fine. The script also says that 27 files are missing, which is fine here.

### If something goes wrong

| Problem | Try this |
|---|---|
| "Filename too long" while JUCE is downloaded | Use a shorter folder, or run `git config --global core.longpaths true` (ask the user, it changes their Git settings). |
| CMake finds no compiler | The C++ tools of Visual Studio are missing (step 1), or the terminal is older than the installation. |
| CMake complains about the generator or platform | Delete `plugin\build` and start step 3 again. |
| `static_assert` about `network_binSize`, `gentle_binSize` or `gentler_binSize` | The file is damaged. `network.bin`, `gentle.bin` and `gentler.bin` must have exactly 102,800 bytes. |
| Compiler errors in our own files | Visual Studio is stricter in some places than the Linux compiler. Make the smallest repair, and keep it correct for Linux too. |
| Line 1 of step 4 is above -80 dB | Do not raise the limit. Look at `Four.h` (four numbers at once) and at the compiler options; `/fp:fast` must not be used. |
| The load is much higher than 14% | Check that it is a Release build. Then look at `transform` in `Cleaner.cpp`: complex numbers can be slower with Visual Studio. |
| The DAW does not show the plugin | Check that the whole folder was copied, that the DAW is 64-bit, and that it searches this folder. |

### How the code works

| File in `plugin/` | What it does |
|---|---|
| `Network.h/.cpp` | The network itself. Plain C++, no JUCE. |
| `Four.h` | Calculates four numbers at once, for Intel/AMD (SSE2) and ARM (NEON). |
| `Cleaner.h/.cpp` | Cleans one channel at 48 kHz: blocks, loudness, pauses, Strength. Spreads the work evenly over time. |
| `Cleaner96.h/.cpp` | The same for 96 kHz, with a 48 kHz copy. |
| `Plugin.cpp` | The JUCE part: settings, window, Mode, Mix, Bypass, delay. |
| `network.bin`, `gentle.bin`, `gentler.bin` | The three trained networks (Normal, Gentle, Gentler), built into the plugin. |
| `export_weights.py` | Writes these three files. Only needed after a new training. |
| `try_engine.cpp`, `check_engine.py` | The check of step 4. |

**Do not change** the plugin codes in `CMakeLists.txt` (`Dstc`, `Dst1`), the names of the settings (`bypass`, `listen`, `mode`, `strength`, `mix`, `pause`), or the order in `getStateInformation`. Saved DAW projects need them. A new setting goes at the end.

### When you are done

- Tell the user where the plugin is, and show the numbers of steps 4 and 5 next to the ones above.
- Update this README: what worked, what you had to repair, which Windows, Visual Studio and DAW you used.
- Ask the user before you commit or push. Do not commit `plugin/build/` or the finished plugin (`.gitignore` already leaves them out).
- Before the user gives the plugin to other people: JUCE has its own licence (AGPL or commercial). The plugin is also not signed, so Windows may warn about it.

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
python train.py elaborate --minutes 25
```

Then make longer and harder audio (18 GB of disk space, about 70 minutes on a PC with 32 threads), and continue with it:

```
python train.py live-data
python train.py hard-data
python train.py static-data
python train.py elaborate --minutes 40 --start elaborate --rate 0.001 --data audio live hard --clip 12 --switch 0.25 --clean-share 0.1 --protect 0.05
python train.py elaborate --minutes 60 --start elaborate --rate 0.001 --data audio live hard static static --clip 12 --batch 2 --switch 0.25 --clean-share 0.1 --protect 0.1
python train.py gentle --minutes 40
python train.py gentle --minutes 60 --start gentle --data live hard static static
python train.py gentler --minutes 50
```

These trainings now work up to 20 kHz and need up to 14 GB of memory on the graphics card. The saved networks had their first rounds at 9 kHz, and the gentle one started from the elaborate network as it was before the harder audio, so a new training will not give exactly the same numbers. Without `--start`, `elaborate` starts from zero. Each training **replaces** the saved network in `models/`. To keep the old one, add `--out other_folder/name.pt`. The saved networks are fully trained. These times are for a fast graphics card, which `train.py` uses by itself. Without one, the elaborate network needs many hours for the same result.

**Train with real songs** (started, no results yet)

`bigger_gentler` has twice as many numbers (49,796). It starts as an exact copy of `gentler` in a bigger body (`grow` in `neural.py`). A third of its training clips come from real songs, given as pairs: the same take with and without static. The other two thirds are the artificial sets `live`, `hard` and `static`, like before.

`gentler_v2` and `gentler_live_v2` have the present size, start from `gentler` and `gentler_live`, and learn from the same mix. They show whether the real songs or the size help.

Why this is needed: on 6 real songs that are kept out of the training, the present networks make the difference from the clean version bigger on average. Lower is better:

| | Real songs with static | The same songs, clean |
|---|---|---|
| Do nothing | -12.6 dB | no change |
| `elaborate` | -5.9 dB | -6.3 dB |
| `gentle` | -10.7 dB | -18.3 dB |
| `gentler` | -11.6 dB | -24.3 dB |
| `live` | -6.3 dB | -6.5 dB |
| `gentle_live` | -10.3 dB | -16.2 dB |
| `gentler_live` | -11.4 dB | -24.9 dB |

1. Put the songs in `real_audio/clean/` and `real_audio/dirty/`, with the same file names. Git ignores this folder. `real_audio.py` explains what the files must be like.
2. `python real_audio.py --louder -0.71` (in these songs, all dirty files are 0.71 dB quieter) checks them, and keeps about 20% of the songs away from the training to judge the result.
3. `python train.py bigger_gentler --minutes 120`, then `gentler_v2` and `gentler_live_v2` with 90 minutes each, one after the other. `bigger_gentler_live` only makes sense if `bigger_gentler` is clearly better. This needs about 20 GB of memory on the graphics card.

Why not bigger still: in the plugin, one channel of the present networks takes 14% of a processor core. This size takes 28%, and 48 channels with a memory of 64 would take 55%, so stereo would be too slow (Intel Xeon Silver 4216). The plugin cannot load the bigger size yet: the sizes in `Network.h` are fixed.

**4. Compare everything and write the table in this README**

```
python compare.py
```

EEMD makes this slow. To run only some methods, name them, for example `python compare.py still_peaks elaborate combined`. The other rows are kept if `results/scores.json` is there; otherwise the table shows only the methods that were run on that PC.

**5. Check that everything works** (a few minutes)

```
python -m unittest
```

**Good next steps**

1. Listen to the files in `results/`. Numbers do not replace ears. Compare `still_peaks`, `gentle` and `combined`.
2. Test on real amp recordings and against soothe. All training sound is artificial, so this is the biggest open question.
3. Improve resonances, the weakest point of every method.
4. Train with more music (`SETS` in `train.py`) or a bigger network. Longer training alone will not help much more.
5. Improve bands with a bigger network. More training audio alone did not help.
6. Let a network only *find* the static and let method 1 remove it. Running one after the other already helps.
7. Train the live networks again. `train.py` already uses the new pause rules for them, but only the gentler live network has been trained since then, and its training audio had no long pauses. The other networks do not use the rules in training yet.
8. Build the plugin for Windows and try it in a DAW: see the [handout](#handout-build-the-plugin-on-windows). After that, build it for Mac.

## The methods

| File | Method |
|---|---|
| `still_peaks.py` | **Method 1.** Finds tones that are always there and subtracts them. Finds frequencies that are too loud under many different notes and applies the opposite EQ. |
| `eemd.py` | **EEMD.** Splits the audio into layers from fast to slow, and finds the layer with the most constant frequency. Then it removes that layer, or makes it less static with wow and flutter. |
| `neural.py`, `train.py` | **Elaborate network.** Has a memory for every frequency, so it can learn what "always there" means. It can also subtract tones. |
| | **Gentle network.** The elaborate network, trained to protect the music. |
| | **Gentler network.** The gentle network, trained to avoid every change of the music above 1 dB. |
| | **Live, gentle live and gentler live networks.** The same three, trained for the plugin. |
| `hard_audio.py` | Harder audio for training only: hum, tones that drift or start halfway, stronger resonances, noise, wide bands, tones from 25 Hz to 20 kHz, subtle static, and long held notes. |

All networks have about 25,700 numbers to learn, which is very small.

## The plugin

`plugin/` has a VST3 plugin that applies a live network, in mono or stereo. **Mode** chooses between three: Normal removes the most, Gentle protects the music, and Gentler hardly ever changes the music by more than 1 dB, but leaves most of the static in. There are also two knobs, a slider and a bypass. **Strength** makes every correction weaker, in dB. **Mix** adds the original sound (100% = only the cleaned sound). Strength is usually the better choice, because a mix brings the static back faster. **Pause threshold** decides what counts as a pause: sound this much quieter than the music (-30 dB at first) is cleaned, but the plugin does not learn from it. Move it up if the noise in your pauses is louder than that, and down if very quiet playing is taken for a pause. With **Listen to removed** you hear only what the plugin takes away. To build it you need CMake and a C++ compiler (JUCE 9.0.7 is downloaded by itself). For Windows, follow the [handout](#handout-build-the-plugin-on-windows). On Linux:

```
cmake -S plugin -B plugin/build
cmake --build plugin/build --config Release
```

The plugin is then in `plugin/build/DeStaticer_artefacts/Release/VST3/`. After a new training, first run `python plugin/export_weights.py`.

- The project must run at 48 or 96 kHz. At 96 kHz the network works on a 48 kHz copy, and only its change is added to the original. At other rates the sound passes through unchanged, and the window says so.
- The delay is 64 ms (65 ms at 96 kHz). The DAW is told about it. It is too much for playing live.
- It uses about 14% of one processor core per channel (Intel Xeon Silver 4216), and twice as much for 2 seconds after a change of mode.
- The C++ network gives the same sound as Python (difference -121 dB). Check it with `python plugin/check_engine.py plugin/build/try_engine`.

A live plugin cannot know the loudness of the whole file, so it follows the loudness. The elaborate network could not handle that well, and it got confused when the music changed: after some minutes it removed only about 40%. So the networks of the plugin were trained further on long clips, in which the music often changes and the volume follows the loudness. In plugin mode, on 30 other pieces of music:

| | Static removed (%) | Error (dB) | Harm to clean music (dB) |
|---|---|---|---|
| Do nothing | 0 | -18.7 | none |
| Normal | 64 | -23.4 | -42.9 |
| Gentle | 46 | -20.7 | -58.5 |
| Gentler | 33 | -20.0 | -67.6 |
| Normal, 2 minutes, other music every 10 seconds | 60 | -22.1 | -39.5 |
| Gentle, 2 minutes, other music every 10 seconds | 42 | -19.9 | -57.6 |
| Gentler, 2 minutes, other music every 10 seconds | 28 | -19.3 | -64.2 |

How often the level of the music changes by more than 1 dB (every third of an octave, about 23 times a second), on the same music:

| | Clean music | With static | Largest change, clean / with static |
|---|---|---|---|
| Normal | 1.93% | 4.04% | 18.9 / 31.8 dB |
| Gentle | 0.65% | 1.22% | 16.6 / 31.9 dB |
| Gentler | 0.00% | 0.18% | 0.9 / 14.1 dB |
| Gentler, 2 minutes, other music every 10 seconds | 0.00% | 0.13% | 1.2 / 10.8 dB |

Static removed (%) in plugin mode for each kind, on 24 new files each:

| Kind of static | Normal | Normal, subtle static | Gentle | Gentle, subtle static | Gentler | Gentler, subtle static |
|---|---|---|---|---|---|---|
| Tones, 25 to 150 Hz | 50 | 40 | 37 | 35 | 26 | 25 |
| Tones, 150 Hz to 9 kHz | 62 | 63 | 57 | 54 | 44 | 41 |
| Tones, 9 to 20 kHz | 91 | 97 | 84 | 95 | 74 | 83 |
| Narrow bands | 52 | 17 | 29 | 8 | 14 | 3 |
| Wide bands | 31 | 15 | 8 | 5 | 3 | 1 |
| Noise | 58 | 41 | 55 | 32 | 27 | 14 |

To train it again:

```
python train.py live-data
python train.py hard-data
python train.py static-data
python train.py live --minutes 45
python train.py live --minutes 45 --start live --data live hard --clip 36 --batch 3 --clean-share 0.1 --protect 0.05
python train.py live --minutes 75 --start live --data live hard static static --clip 18 --batch 2 --clean-share 0.1 --protect 0.1
python train.py gentle_live --minutes 45
python train.py gentler_live --minutes 70
python plugin/export_weights.py
```

The first three commands need 18 GB of disk space and took about 70 minutes on a PC with 32 threads. The training needs 14 GB of memory on the graphics card, and it first starts from the elaborate network in `models/`. The gentler one continues from `gentle_live`. Two trainings ran at the same time on one card; alone it needs less time. Continuing from `gentler` instead was slightly worse. The gain from this training is small: with the `gentler` network of `clean.py`, the plugin removed 25 instead of 28% in the 2-minute files.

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
.venv\Scripts\python clean.py my_song.wav -m gentle
```

**Linux or Mac:** install as described in [Continue on another PC](#continue-on-another-pc), then use `python clean.py my_song.wav`.

- The results go to the folder `cleaned`, or the one after `-o`. A file with the same name in that folder is replaced. The originals are never changed.
- `-m` chooses the method: `combined` (the default, removes the most), `gentle`, `gentler`, `live`, `elaborate` or `still_peaks`.
- Use `-m gentle` to protect the music. It leaves some static in, especially resonances.
- Use `-m gentler` if the music must stay as intact as possible. It hardly ever changes the music by more than 1 dB, but removes only about a third of the static.
- `-m live` uses the network of the plugin. After the last training it is just as good as `combined`, also in files in which the sound changes.
- `--strength 50` applies half of every correction, in dB: a frequency that would go down by 30 dB goes down by 15 dB. On 15 validation pieces this removed 45% of the static, and a mix of 50% only 29%.
- `--mix 80` gives 80% cleaned sound and 20% original (the default is 100). Both line up exactly, so there is no echo. The original brings its static along: with 20% of it, the static drops by at most 14 dB, with 50% by at most 6 dB. To protect the music, `-m gentle` works much better than a mix.
- `--pause -40` changes what counts as a pause (from -60 to -10, the default is -30): sound this much quieter than the music is cleaned, but the networks do not learn from it. Use a higher number, such as -20, if the noise in the pauses is loud.
- `--listen-removed` also writes `my_song_removed.wav`: the original minus the result. If you hear music in it, the correction is too strong.
- WAV files with any sample rate work, and stereo stays stereo. The result is a 32-bit float WAV file.
- Long files are cleaned in pieces of 5 seconds, because the network gets weaker in long audio.

To score another tool, such as a plugin in a DAW, process the files in `test_audio/` and save them in another folder **with the same file names**, at 48 kHz. Then run `python measure.py that_folder/`.

## Known limits

- All sound is made by code. We still need real amp recordings.
- Method 1 reads the whole file first. Its cuts have no delay, but finding the static needs several seconds of music with different notes.
- Method 1 does not look for resonances below 500 Hz, and it expects tones that never change their pitch.
- A resonance *before* the distortion is not in this test. The distortion spreads it over many frequencies, so a cut cannot repair it.
