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
<!-- results:end -->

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

- It ends up closer to the clean audio than doing nothing, and it hardly touches clean music. No other method is as gentle.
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

- The plugin works on Linux and on Windows. On 28 December 2026 it was built on Windows 11 with Visual Studio 2022 Build Tools (MSVC 19.44) and CMake 4.5, without any repair. It passed steps 4 and 5, and `setup.bat` worked too.
- A user has tried version 0.1.0 on real material and says it works quite well. The list in step 6 has not been checked point by point.
- Version 0.2.0 added the pictures, Low limit, High limit, Attack and Freeze. It passed the same checks on Windows, but has not been built on Linux yet.
- On 28 December 2026 version 0.1.0 was built on Linux with the build commands below (without `-A x64`), and passed the check in step 4.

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

3. **Check the controls** (Low limit, High limit, Attack, Freeze) in a small Python host. It must end without "BAD".

   ```
   .venv\Scripts\python -m pip install pedalboard
   .venv\Scripts\python plugin\check_plugin.py plugin\build\DeStaticer_artefacts\Release\VST3\De-Staticer.vst3
   ```

### Step 6: install it and try it in the DAW

Copy the whole folder `De-Staticer.vst3` to `C:\Program Files\Common Files\VST3` (needs administrator rights, and the DAW must be closed). Then let the DAW search for new plugins. It is listed as "De-Staticer" by "de_staticer".

You probably cannot do this part alone. Ask the user to do it with you:

- [ ] The plugin is found, its window opens, and it says "Working. Delay: 64 ms" in a project at 48 kHz.
- [ ] At 96 kHz it works too. At 44.1 kHz it says "Not working: set the project to 48 or 96 kHz", and the sound passes through unchanged. That is intended.
- [ ] The DAW corrects the delay: a track with the plugin stays in time with the other tracks, also with Bypass on.
- [ ] Mode, Strength, Pause threshold, Low limit, High limit, Attack, Freeze, Bypass and Delta work without clicks. A change of Mode is heard only after about 2 seconds. That is intended.
- [ ] After saving and opening the project, all settings are back, also a frozen reduction, except Delta. It is always off, so nobody renders with it by accident.
- [ ] It works on a mono and on a stereo track.

**Measure it in the DAW.** Put these three files from `test_audio\` in a 48 kHz project, with the plugin at Strength 100% and Pause threshold -30 dB. Render each file on its own from its start, as a 32-bit float WAV at 48 kHz, with the same file name, into an empty folder. Then run `.venv\Scripts\python measure.py that_folder`. Expected:

| File | Normal: removed / error | Gentle: removed / error |
|---|---|---|
| `riff1_steady.wav` | 56% / -39.1 dB | 45% / -40.0 dB |
| `lead1_mixed.wav` | 67% / -23.1 dB | 61% / -21.3 dB |
| `chords2_clean.wav` | - / -44.3 dB | - / -58.1 dB |

Small differences are fine. The script also says that 27 files are missing, which is fine here.

### If something goes wrong

| Problem | Try this |
|---|---|
| "Filename too long" while JUCE is downloaded | Use a shorter folder, or run `git config --global core.longpaths true` (ask the user, it changes their Git settings). |
| CMake finds no compiler | The C++ tools of Visual Studio are missing (step 1), or the terminal is older than the installation. |
| CMake complains about the generator or platform | Delete `plugin\build` and start step 3 again. |
| `static_assert` about `network_binSize` or `gentle_binSize` | The file is damaged. `network.bin` and `gentle.bin` must have exactly 102,800 bytes. |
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
| `Reduction.h` | What is taken away, for the window and for Freeze. |
| `Transients.h` | Finds the start of notes, for Attack. |
| `Plugin.cpp` | The JUCE part: settings, window, Mode, Bypass, delay. |
| `Pictures.h` | The heatmap and the level meter in the window. |
| `Dips.h`, `ProQ.h` | Find the dips for the export, and write the preset for Pro-Q 4. |
| `Reaper.h` | In Reaper: adds Pro-Q 4 or ReaEQ with the dips behind the plugin. |
| `network.bin`, `gentle.bin` | The two trained networks, built into the plugin. |
| `export_weights.py` | Writes these two files. Only needed after a new training. |
| `try_engine.cpp`, `check_engine.py` | The check of step 4. |
| `check_plugin.py` | The check of the controls in step 5. |

**Do not change** the plugin codes in `CMakeLists.txt` (`Dstc`, `Dst1`), the names of the settings (`bypass`, `listen`, `mode`, `strength`, `pause`, `low`, `high`, `attack`, `freeze`), or the order in `getStateInformation`. Saved DAW projects need them. A new setting goes at the end. Up to version 0.2.1 there was also a `mix`; its place in `getStateInformation` is kept, so old projects still open.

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
```

These trainings now work up to 20 kHz and need up to 14 GB of memory on the graphics card. The saved networks had their first rounds at 9 kHz, and the gentle one started from the elaborate network as it was before the harder audio, so a new training will not give exactly the same numbers. Without `--start`, `elaborate` starts from zero. Each training **replaces** the saved network in `models/`. To keep the old one, add `--out other_folder/name.pt`. The saved networks are fully trained. These times are for a fast graphics card, which `train.py` uses by itself. Without one, the elaborate network needs many hours for the same result.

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
7. Train the live networks again. `train.py live` and `gentle_live` already use the new pause rules, but the saved networks have never been trained with them. The other networks do not use the rules in training yet.
8. Go through the DAW list in step 6 of the [handout](#handout-build-the-plugin-on-windows). After that, build the plugin for Mac.

## The methods

| File | Method |
|---|---|
| `still_peaks.py` | **Method 1.** Finds tones that are always there and subtracts them. Finds frequencies that are too loud under many different notes and applies the opposite EQ. |
| `eemd.py` | **EEMD.** Splits the audio into layers from fast to slow, and finds the layer with the most constant frequency. Then it removes that layer, or makes it less static with wow and flutter. |
| `neural.py`, `train.py` | **Elaborate network.** Has a memory for every frequency, so it can learn what "always there" means. It can also subtract tones. |
| | **Gentle network.** The elaborate network, trained to protect the music. |
| | **Live and gentle live networks.** The same two, trained for the plugin. |
| `hard_audio.py` | Harder audio for training only: hum, tones that drift or start halfway, stronger resonances, noise, wide bands, tones from 25 Hz to 20 kHz, subtle static, and long held notes. |

All networks have about 25,700 numbers to learn, which is very small.

## The plugin

`plugin/` has a VST3 plugin that applies a live network, in mono or stereo. **Mode** chooses between two: Normal removes the most, Gentle protects the music. **Strength** makes every correction weaker, in dB. **Pause threshold** decides what counts as a pause: sound this much quieter than the music (-30 dB at first) is cleaned, but the plugin does not learn from it. Move it up if the noise in your pauses is louder than that, and down if very quiet playing is taken for a pause. With **Delta** you hear only what the plugin takes away.

The window also shows what happens, and has controls to steer it. You can make it larger at its bottom right corner, and the project remembers the size.

- **The picture** shows the reduction from 30 Hz to 20 kHz: the average of the last seconds at the top, and below it a heatmap of about 10 seconds. The brighter, the more is taken away. Point at a frequency to read the numbers. It shows the reduction before Attack.
- **Low limit** and **High limit**: nothing is reduced below and above them. They are the two lines in the picture: move them with the mouse, or double-click one to switch it off. The reduction fades out over a third of an octave. 30 Hz and 20 kHz mean no limit.
- **The level meter** shows the input compared to the loudness of the music, on the same scale as the pause threshold. Blue is music, amber is below the threshold. The white line is the **Pause threshold**: move it with the mouse, or double-click it for -30 dB.
- **Attack** (0 to 50 ms) lets the start of every note through without reduction, and then takes 15 ms to come back. The static comes through for that moment too. It never opens before the note: in version 0.2.0 it opened 3 ms earlier, and the static was heard alone in the gap, like a click. It needs a clear pick: on the test music it found 39 of 41 notes in the riffs, but only about half of the notes in chords and leads.
- **Freeze** keeps the average reduction of the last 3 seconds as a fixed EQ, until you switch it off. It is saved with the project. Strength and the limits still work on it, Mode does not. Like every fixed EQ it also cuts the notes that run into it: on `lead1_mixed` the music lost was 12.8 dB instead of 1.9. It suits resonances best (87% removed on `chords1_resonance`, 71% without Freeze). For tones, use less Strength.
- **Export...** (with Freeze on) turns the frozen reduction into up to 3 bells for a normal equalizer: the deepest dips of at least 3 dB. The white line in the picture shows them. **Save as Pro-Q 4 preset** makes a preset for FabFilter Pro-Q 4. It is in Pro-Q 4 under "De-Staticer", with the name of the track and the time. It uses Strength and the limits as they are now. If the two channels differ, it uses their average. Pro-Q 4 must have its presets in `Documents/FabFilter/Presets/Pro-Q 4`. Switch the De-Staticer off when you use the preset, or the static is cut twice.
- **To FabFilter Pro-Q 4** and **To ReaEQ** are in the same menu, only in Reaper. They add the equalizer with these dips right behind the De-Staticer, in the track or the item, and bypass the De-Staticer so nothing is cut twice. Choose it again after a change and the same equalizer gets the new dips: they use its first 3 bands, and your other bands stay. If you try both, the one you did not choose last is switched off. All of it is one undo step. They do not work in input effects or inside an effect container.

To build it you need CMake and a C++ compiler (JUCE 9.0.7 is downloaded by itself). For Windows, follow the [handout](#handout-build-the-plugin-on-windows). On Linux:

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
| Normal, 2 minutes, other music every 10 seconds | 60 | -22.1 | -39.5 |
| Gentle, 2 minutes, other music every 10 seconds | 42 | -19.9 | -57.6 |

Static removed (%) in plugin mode for each kind, on 24 new files each:

| Kind of static | Normal | Normal, subtle static | Gentle | Gentle, subtle static |
|---|---|---|---|---|
| Tones, 25 to 150 Hz | 50 | 40 | 37 | 35 |
| Tones, 150 Hz to 9 kHz | 62 | 63 | 57 | 54 |
| Tones, 9 to 20 kHz | 91 | 97 | 84 | 95 |
| Narrow bands | 52 | 17 | 29 | 8 |
| Wide bands | 31 | 15 | 8 | 5 |
| Noise | 58 | 41 | 55 | 32 |

To train it again:

```
python train.py live-data
python train.py hard-data
python train.py static-data
python train.py live --minutes 45
python train.py live --minutes 45 --start live --data live hard --clip 36 --batch 3 --clean-share 0.1 --protect 0.05
python train.py live --minutes 75 --start live --data live hard static static --clip 18 --batch 2 --clean-share 0.1 --protect 0.1
python train.py gentle_live --minutes 45
python plugin/export_weights.py
```

The first three commands need 18 GB of disk space and took about 70 minutes on a PC with 32 threads. The training needs 14 GB of memory on the graphics card, and it first starts from the elaborate network in `models/`.

JUCE has its own licence (AGPL or commercial), which matters if you share the plugin.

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
- `-m` chooses the method: `combined` (the default, removes the most), `gentle`, `live`, `elaborate` or `still_peaks` (the gentlest).
- Use `-m gentle` if the music must stay as intact as possible. It leaves some static in, especially resonances.
- `-m live` uses the network of the plugin. After the last training it is just as good as `combined`, also in files in which the sound changes.
- `--strength 50` applies half of every correction, in dB: a frequency that would go down by 30 dB goes down by 15 dB. On 15 validation pieces this removed 45% of the static, and a mix of 50% only 29%.
- `--mix 80` gives 80% cleaned sound and 20% original (the default is 100). Both line up exactly, so there is no echo. The original brings its static along: with 20% of it, the static drops by at most 14 dB, with 50% by at most 6 dB. To protect the music, `-m gentle` works much better than a mix.
- `--pause -40` changes what counts as a pause (from -60 to -10, the default is -30): sound this much quieter than the music is cleaned, but the networks do not learn from it. Use a higher number, such as -20, if the noise in the pauses is loud.
- `--low 200 --high 8000` reduces only between these two frequencies, `--attack 20` lets the first 20 ms of every note through, and `--freeze` applies the average reduction of the whole file as a fixed EQ. They work like in [the plugin](#the-plugin).
- `--listen-removed` also writes `my_song_removed.wav`: the original minus the result. If you hear music in it, the correction is too strong.
- WAV files with any sample rate work, and stereo stays stereo. The result is a 32-bit float WAV file.
- Long files are cleaned in pieces of 5 seconds, because the network gets weaker in long audio.

To score another tool, such as a plugin in a DAW, process the files in `test_audio/` and save them in another folder **with the same file names**, at 48 kHz. Then run `python measure.py that_folder/`.

## Use it in Reaper

`reaper/De-Static (offline).lua` cleans the selected items with `clean.py`. The methods for whole files are better than the live plugin, so you can look for good settings with the plugin, and then let the script do the work.

**Install:** run `setup.bat`. Then in Reaper: Actions > Show action list > New action > Load ReaScript, and choose the file in the folder `reaper`. Leave it there, because it needs the Python files.

**Use:** select items and run the action.

1. The script reads the settings of the De-Staticer plugin on the take or the track. Mode Normal becomes `combined`, Gentle becomes `gentle`. You can change everything in the window that opens. Without the plugin it starts with the normal settings.
2. The files are cleaned in the background.
3. Every item gets the result as a new take. The original take stays below it, and one Undo removes everything. The plugin is switched off, so the sound is not cleaned twice. This is for the whole track, also for items that you did not select.

- The new files are in the folder `De-Static` in the media folder of the project. Save the project first, or they go to the standard folder of Reaper.
- The whole source file is cleaned, also when the item shows only a part of it. So the network can hear more music, and the item can still be made longer.
- With **Freeze** on in the plugin, the script applies exactly this frozen EQ. That sounds like the plugin, not better. For the best quality, answer "n" at Freeze.
- Only WAV files work. Glue other items first.
- It was tested with Reaper 7.78 on Windows.

| File | What it does |
|---|---|
| `reaper/De-Static (offline).lua` | The part inside Reaper |
| `reaper/run_job.py` | Runs `clean.py` in the background |
| `plugin_settings.py` | Reads the frozen reduction from the data of the plugin |

`limits()`, `average_reduction()` and `attack_gate()` in `clean.py` do the same as `setRange()`, `decibels()` and `Transients.h` in `plugin/`. Change them together.

## Known limits

- All sound is made by code. We still need real amp recordings.
- Method 1 reads the whole file first. Its cuts have no delay, but finding the static needs several seconds of music with different notes.
- Method 1 does not look for resonances below 500 Hz, and it expects tones that never change their pitch.
- A resonance *before* the distortion is not in this test. The distortion spreads it over many frequencies, so a cut cannot repair it.
