# de_staticer

## The 10-second pitch

> **Amp plugins can whistle on fixed frequencies while the notes move. EQ cuts the music too. Our tiny neural network removes 60% of it live, and barely touches the notes.**

You choose how careful it is. There are three networks, each in a version for files and a live version for the plugin:

| Model | Used in | Static removed (%) | Error (dB) | Harm to clean music (dB) | Music changed by more than 1 dB, clean / with static |
|---|---|---|---|---|---|
| *Do nothing* | | 0 | -19.0 | none | 0% / 0% |
| **Baseline** | `clean.py -m elaborate` | 66 | -23.7 | -42.9 | 0.83% / 2.45% |
| **Baseline live** | Plugin, Neural normal | 61 | -23.1 | -43.9 | 2.05% / 3.45% |
| **Gentle** | part of `clean.py -m gentle` | 48 | -21.5 | -63.4 | 0.17% / 0.59% |
| **Gentle live** | Plugin, Neural gentle | 43 | -21.0 | -63.0 | 0.31% / 0.66% |
| **Gentler** | `clean.py -m gentler` | 34 | -20.6 | -70.6 | 0.00% / 0.17% |
| **Gentler live** | Plugin, Neural gentler | 29 | -20.2 | -68.9 | 0.00% / 0.18% |
| *Still peaks + baseline* | `clean.py` (the default) | 73 | -24.5 | -38.6 | 1.73% / 3.11% |
| *Still peaks + gentle* | `clean.py -m gentle` | 60 | -24.0 | -56.6 | 1.07% / 1.93% |

- **Static removed:** how much of it can no longer be heard above the music. Higher is better.
- **Error:** everything that differs from the clean audio. Lower is better.
- **Harm to clean music:** the same, for files with nothing to repair. Lower is better.
- **Music changed by more than 1 dB:** the share of moments in which this happened. Lower is better.

Measured on 30 artificial test files, not on real recordings. More tables: [comp.md](comp.md).

**Where to go:** [use the plugin](#the-plugin) · [clean files](#clean-files) · [clean items in Reaper](#clean-items-in-reaper) · [build the plugin on Windows](#handout-build-the-plugin-on-windows) · [work on the project](#continue-on-another-pc)

## The problem

"Static" can mean two things, and each needs a different fix:

| Type | What happens | Best fix |
|---|---|---|
| **Added tone** | A whine, often with harmonics, on top of the music. Its level is constant or follows the music. | Estimate it and subtract it. |
| **Resonance** | The amp or cabinet boosts a narrow frequency. You hear it only when the notes excite it. | Turn it down by the same amount. |

It can be much quieter than the music and still disturb. Notes run into it, so a plain cut also removes music. Our main idea is **time**: the harmonics of a note move when the note changes, and static does not.

## The plugin

A VST3 plugin for mono and stereo, at 48 or 96 kHz. It is tested on Windows. To install it, copy the whole folder `De-Staticer.vst3` to `C:\Program Files\Common Files\VST3` and let the DAW search for new plugins.

| Control | What it does |
|---|---|
| **Mode** | Three networks: **Neural normal** removes the most. **Neural gentle** protects the music. **Neural gentler** hardly ever changes the music by more than 1 dB, but leaves most of the static in. And three methods without a network, see below: **Peaks**, **Variance** and **Covariance**. A change is heard after about 2 seconds. |
| **Strength** | Makes every correction weaker, in dB. |
| **Attack** | Lets the first 0 to 50 ms of every note through without reduction, static included. It needs a clear pick: it found 39 of 41 notes in the test riffs, but only about half in chords and leads. |
| **Pause threshold** | The white line in the level meter. Sound this much quieter than the music (-30 dB at first) is cleaned, but not learnt from. Move it up if your pauses are noisy, and down if very quiet playing is taken for a pause. |
| **Low / High limit** | The two vertical lines in the picture. Nothing is reduced below and above them. |
| **Emphasis** | Sets how strong the reduction is in each area: +6 dB makes it twice as strong, -6 dB half as strong (+10 dB: 3 times, -16 dB: a sixth). It has five bands, the dots on the heatmap: a low shelf (L), three bells (1, 2, 3) and a high shelf (H). Drag a dot for frequency and gain, use the mouse wheel for Q, and double-click it to switch it off. It also works with Freeze. |
| **The ear** | Move the mouse close to a dot, and a little window shows its frequency, gain and Q. Drag these numbers up or down, or double-click them to type. With the ear you hear only the area of this band, as it comes in, or with Delta what is removed there. Click it to switch it on or off, or hold it. Drag the dot meanwhile to search for a resonance. It is never rendered, and it ends when you close the window. |
| **Fill drive** | Fills the holes that the reduction made with harmonics of the music itself, see below. 0 switches it off. Up to 100% they get denser and stay below the music, up to 200% they also get louder than it. The line **Fill settings** opens the rest. |
| **Emphasis as equalizer** | Turns the plugin into an EQ. You hear the emphasis curve on the sound that comes in, and nothing else is done. The curve turns red and shows **CLIP** when the result goes over 0 dB, until 2 seconds have passed without it. It is only a warning: nothing is cut off inside the plugin. |
| **Fill drive as saturator** | Turns the plugin into a saturator. Fill drive and the Fill settings work on the whole sound that comes in, and Amount mixes it. It stays about as loud as the input. Smooth and Width do nothing here, and nothing above 19.9 kHz is left in the saturated sound. |
| **Auto gain** | Makes the result about as loud as the input (12 dB up or down at most), so Bypass is a fair comparison. It is on at first. It ignores the fill, so a drive above 100% still gets louder. |
| **Freeze** | Keeps the reduction as the curve shows it, as a fixed EQ. The tone stays the same as just before. The fill then uses the frozen curve too. It is saved with the project. Mode has no effect on it. |
| **Delta** | You hear only what is removed. It is not saved, so nobody renders with it by accident. |
| **Export...** | Turns the frozen reduction into a normal EQ, see below. |

The heatmap shows the reduction of the last 10 seconds. Brighter means more. The emphasis lies on top of it, so you can put it exactly on a resonance. The curve below it shows the average reduction of the last 3 seconds. Loud moments count more. Double-click a line or slider to reset it, and drag the bottom right corner to resize the window.

The two "as" buttons are saved and rendered, unlike Delta. The window says when no static is removed.

**Freeze** is best for resonances. A fixed EQ cannot follow the notes like the live network, so it removes fewer tones. If it cuts too little, raise the emphasis at that place. Emphasis everywhere is like more Strength: it removes more static and more music. On average over the 24 test files with static, and 6 without:

| | Static removed | Resonances removed | Music lost | Error | Harm to clean music |
|---|---|---|---|---|---|
| Live | 61% | 57% | 1.2 dB | -23.1 dB | -43.9 dB |
| Live, emphasis +6 dB everywhere | 73% | 71% | 2.8 dB | -22.8 dB | -39.9 dB |
| Live, emphasis -6 dB everywhere | 36% | 33% | 0.7 dB | -22.3 dB | -49.3 dB |
| Live, fill drive 50% | 57% | 50% | 0.9 dB | -23.1 dB | -44.9 dB |
| Frozen | 36% | 66% | 1.0 dB | -21.7 dB | -49.5 dB |
| Frozen, emphasis +6 dB everywhere | 45% | 83% | 2.3 dB | -21.4 dB | -44.0 dB |
| Frozen, fill drive 50% | 33% | 57% | 0.8 dB | -21.6 dB | -51.2 dB |

The three frozen rows were measured with the Normal network from before 1 January 2027. In Python, the new one removes at most 3 points less or more there.

**The methods without a network** look at 848 small frequency bands (23 Hz each) over the last 8 seconds. They skip everything below the pause threshold, and need 2 to 4 seconds of music before they start:

| Mode | What it turns down | Good for |
|---|---|---|
| **Peaks** | Up to 8 tones and 8 resonances, down to the peaks around them. This is like dragging down the peaks of a spectrum by hand. Clear peaks alone say nothing, because every harmonic of a note is one. So a peak only counts if it also stands out in its weaker moments, or if its harmonics are louder than the ones around it and the sound between them too. | Resonances and whistles |
| **Variance** | The bands whose loudness changes the least: the lowest fifth, and only below 8 dB (standard deviation). | Whistles with a constant level |
| **Covariance** | The bands that follow the others the least: the lowest fifth, and only if they move less than half as much with the average of the others. Their own standard deviation must be below 9 dB, because single notes go their own way too. | The same, and a bit more of the whistles that follow the music |

Bands that are 70 dB quieter than the music are ignored in Variance and Covariance. Nothing is turned down by more than 18 dB, before the emphasis. A loud note on top of a whistle is mostly left alone. The test files, when the methods hear them for the second time:

| Mode | Static removed | Constant tones | Resonances | Music lost | Error | Harm to clean music | Clean bass changed by more than 1 dB |
|---|---|---|---|---|---|---|---|
| *Do nothing* | 0% | 0% | 0% | 0.4 dB | -19.0 dB | none | 0% |
| Neural normal | 69% | 68% | 70% | 1.4 dB | -24.5 dB | -47.5 dB | 2.8% |
| Neural gentle | 52% | 60% | 29% | 0.6 dB | -21.8 dB | -69.3 dB | 0.7% |
| Neural gentler | 37% | 47% | 15% | 0.5 dB | -20.8 dB | -72.5 dB | 0.01% |
| *Neural gentler, before 31 December 2026* | 39% | 47% | 14% | 0.5 dB | -20.9 dB | -70.7 dB | 0.5% |
| Peaks | 29% | 19% | 28% | 1.9 dB | -18.6 dB | -55.7 dB | 0.7% |
| Variance | 19% | 24% | 3% | 1.2 dB | -18.9 dB | -72.0 dB | 9.7% |
| Covariance | 21% | 30% | 2% | 1.4 dB | -18.3 dB | -50.5 dB | 9.4% |

The last column comes from 24 other pieces with bass, 16 seconds each. Normal and Gentle were measured on another 24 pieces of the same kind. Do not use Variance and Covariance on bass: its long, even notes look like static to them.

So the networks are clearly better here. The other three need only 0.5 to 3% of a core. Peaks finds resonances in dense, distorted sounds. In a single melody it hardly finds any, because every harmonic stands out there. Variance and Covariance do not find resonances, because these get louder and quieter with the music.

**Fill drive** saturates a copy of the cleaned sound like a tape machine and a transformer. The copy gets much deeper holes first, so no static is left in it. Only the new harmonics that fall into the holes are added, as much as the hole is deep. They follow the music around the hole. Below 10% drive they also get quieter, down to nothing at 0.

Up to 100% drive the fill stays below the music around the hole. This sounds natural, but it is so mild that the music mostly hides it. From 100 to 200% it gets up to 24 dB louder (150%: 12 dB) and is saturated more, so you clearly hear it over the music. Look at the level of the track there, and use **Amount** if you want the dense sound but less of it.

| Setting | What it does |
|---|---|
| **Amount** | How much is filled in. Less Strength also means less fill. |
| **Tone** | 0% is dark (transformer), 100% is bright (tape). |
| **Low shelf** | -8 to +8 dB in front of the saturation, a very gentle shelf (half of it at 300 Hz). More lows make thicker harmonics, less make them clearer. It needs no opposite afterwards, because the fill gets its loudness from the music around the hole anyway. |
| **Memory** | Magnetic hysteresis, core flux, bias shift and self-erasure |
| **Smooth** | Rounds off peaks of a few milliseconds. The fill still follows the music. |
| **Width** | 0% fills exactly the holes, more also next to them. |
| **Movement** | Makes the fill live, like a real machine that is never quite the same, see below. 0% switches it off. Up to 100% it is subtle, then you clearly hear it, and from 190% it is too much. |
| **Playback / Rendering** | Light is ADAA only, High adds 2x and Highest 4x oversampling. The delay is the same. |
| **Listen to fill** | You hear only the fill. It is not saved. |

"Static removed" gets lower with the fill because it counts everything that is louder than the clean music, also the fill. With Freeze, the fill uses the frozen curve and the loudness it knew at that moment, so it does not learn again when you jump to another place. Only **Movement** still moves. Nobody has compared the fill by ear in a careful test yet. An equalizer from Export does not fill anything.

**Movement** has five parts. None of them touches the music itself, only the fill:

- **Flutter:** the fill comes a tiny bit earlier or later all the time. Most of it is the same for both channels, and a small part is not. So left and right differ more and more towards the highs, and hardly in the lows.
- **Breathing highs:** their loudness wanders, in three areas and on both channels separately.
- **Grain:** noise in the holes. It follows the envelope of the music (1 ms up, 20 ms down), so there is none without music.
- **Drifting bias:** the harmonics slowly change their colour.
- **Unequal channels:** drive, bias and highs differ a bit all the time, like with real parts.

In mono, the highs of the fill get a bit quieter. Up to 100% drive, the fill can get louder than the music around the hole for a moment. The randomness belongs to the place in the song, so rendering the same part again gives exactly the same sound. A render that starts at another place gets other grain. `clean.py` counts the time from the start of the file, so it does not move exactly like the plugin.

**Export** turns the frozen reduction into bands of a normal equalizer. Pro-Q 4 gets one band for every resonance, also the small ones, so you can listen to each of them and switch off or change what you do not like. The white line and its dots show them. Only what stands out by less than 0.5 dB is left out. Pro-Q 4 has 24 bands, so if there are more resonances, it gets the 24 clearest. ReaEQ gets only the main dips: up to 4, of at least 1 dB. Without such a dip, its menu item is grey. The auto gain is not exported.

- **To FabFilter Pro-Q 4** and **To ReaEQ** (only in Reaper) add the equalizer right behind the De-Staticer and bypass the De-Staticer. Export again to update it: this sets its bands again and leaves the bands that you added alone. If you export to the other equalizer, the first one is switched off. One undo reverses it. This does not work in input effects or effect containers.
- **Save as Pro-Q 4 preset** works in every DAW. Look in Pro-Q 4 under "De-Staticer". Then bypass the De-Staticer yourself, or the static is cut twice.
- Very deep, narrow cuts come out shallower: Pro-Q 4 stops at -30 dB.

**Good to know**

- The delay is 142 ms, also without the fill. The DAW corrects it, but it is too much for playing live.
- It uses about 14% of one core of an Intel Xeon Silver 4216 per channel, and twice as much for 2 seconds after a change of mode. Without a network it is 0.5 to 3%. The fill needs 3 to 5% more.
- At other sample rates the sound passes through unchanged, and the window says so.
- Until version 1.0, an update may change or reset settings in older projects.

## Clean files

**Windows:** install [Python](https://www.python.org/downloads/) (3.10 to 3.13, 64-bit) and double-click `setup.bat`. Then, in a command prompt in this folder:

```
.venv\Scripts\python clean.py my_song.wav
.venv\Scripts\python clean.py my_folder -o my_results
.venv\Scripts\python clean.py my_song.wav -m gentle
```

**Linux or Mac:** install as in [Continue on another PC](#continue-on-another-pc), then use `python clean.py my_song.wav`.

The results go to the folder `cleaned`, or the one after `-o`. Files with the same name there are replaced. The originals never change.

| Option | What it does |
|---|---|
| `-m` | The method: `combined` (the default, removes the most), `gentle` (the best balance), `gentler` (when the music must not be touched), `live` (the plugin's Normal network), `elaborate` or `still_peaks` |
| `--strength 50` | Half of every correction, in dB |
| `--mix 80` | 80% cleaned sound and 20% original. Strength is usually better: with 20% original, the static drops by at most 14 dB. |
| `--pause -40` | The pause threshold (-60 to -10) |
| `--low 200 --high 8000`, `--attack 20` | As in the plugin |
| `--emphasis-bell 10 1800 12` | As in the plugin: dB, Hz and Q. Also `--emphasis-low-shelf` and `--emphasis-high-shelf`. Use `--emphasis-bell` again for more bells. |
| `--fill-drive 50` | Fills the holes, as in the plugin (0 to 200). Also `--fill-amount`, `--fill-tone`, `--fill-memory`, `--fill-smooth`, `--fill-width`, `--fill-lows` and `--fill-movement` (0 to 200). |
| `--freeze` | The typical reduction of the whole file as a fixed EQ |
| `--listen-removed` | Also writes what was removed. If you hear music in it, the correction is too strong. |

WAV files with any sample rate work, and stereo stays stereo. The result is a 32-bit float WAV file.

## Clean items in Reaper

`reaper/De-Static (offline).lua` cleans the selected items with `clean.py`. The methods for files are better than the live plugin, so find good settings with the plugin and let the script do the work.

**Install:** run `setup.bat`. Then in Reaper: Actions > Show action list > New action > Load ReaScript. Choose the file in the folder `reaper` and leave it there.

**Use:** select items and run the action.

1. It reads the settings of the De-Staticer on the take or track. Normal becomes `combined`, Gentle `gentle` and Gentler `gentler`. You can change everything in the window that opens. Write the three settings of an emphasis band (dB, Hz, Q) and the eight of the fill with spaces between them. The first one is the gain or the drive, and 0 switches it off.
2. The files are cleaned in the background.
3. Every item gets the result as a new take. One undo removes everything. The plugin is switched off for the whole track, so nothing is cleaned twice.

- The new files go to `De-Static` in the media folder of the project. Save the project first.
- With **Freeze** on, the script applies exactly this frozen EQ, which is not better than the plugin. For the best quality, answer "n" at Freeze.
- Only WAV files work. Glue other items first.

## How it works

| File | What it is |
|---|---|
| `still_peaks.py` | **Still peaks.** Finds tones that are always there and subtracts them. Finds frequencies that are too loud under many different notes and turns them down. |
| `neural.py`, `train.py` | **The networks.** They remember every frequency, so they can learn what "always there" means. All have the same structure and only 25,700 numbers. They differ in their training. |
| `fill.py` | **The fill.** Harmonics of the music for the holes. |
| `eemd.py` | **EEMD.** Splits the audio into layers and changes the stillest one. It did not work. |
| `make_test_audio.py`, `measure.py` | The test audio, and the score. |
| `hard_audio.py` | Harder audio, only for training. |

### All methods compared

Averages over 24 test files with a problem. "Harm to clean music" comes from 6 more files. Time is on one core of an Intel Xeon Silver 4216. "Music lost" is how much the music was turned down at the frequencies of the problem.

<!-- results:start -->
| Method | Static removed (%) | Music lost (dB) | Error (dB) | Harm to clean music (dB) | Time for 10 s of audio | Near real time? |
|---|---|---|---|---|---|---|
| Do nothing | 0 | 0.4 | -19.0 | none | - | - |
| Deep static EQ, told the exact frequencies | 80 | 6.8 | -12.7 | none | 0.11 s | Yes, no delay |
| Still peaks (method 1) | 46 | 0.3 | -23.7 | -87.2 | 2.24 s | Partly: the cuts have no delay, but it must listen to the music first |
| EEMD, remove the still layer | 1 | 1.8 | -12.3 | -39.8 | 57 s | No, 6x too slow |
| EEMD, wow and flutter on the still layer | -7 | 1.1 | -10.9 | -39.8 | 57 s | No, 6x too slow |
| Elaborate neural network | 66 | 1.3 | -23.7 | -42.9 | 1.96 s | Yes, about 43 ms delay |
| Still peaks, then the elaborate network | 73 | 0.8 | -24.5 | -38.6 | 4.05 s | Partly, like still peaks, plus the delay of the network |
| Still peaks, then the gentle network | 60 | 0.4 | -24.0 | -56.6 | 4.08 s | Partly, like still peaks, plus the delay of the network |
| Gentler neural network | 34 | 0.4 | -20.6 | -70.6 | 1.85 s | Yes, about 43 ms delay |

Static removed (%) / error (dB) for each kind of problem:

| Method | steady | following | resonance | mixed |
|---|---|---|---|---|
| Do nothing | 0 / -26.5 | 0 / -24.7 | 0 / -9.9 | 0 / -14.9 |
| Deep static EQ, told the exact frequencies | 89 / -12.0 | 91 / -11.4 | 57 / -17.3 | 82 / -10.2 |
| Still peaks (method 1) | 61 / -38.7 | 34 / -25.4 | 25 / -12.6 | 63 / -18.1 |
| EEMD, remove the still layer | 2 / -12.8 | -4 / -15.5 | -0 / -9.6 | 5 / -11.2 |
| EEMD, wow and flutter on the still layer | -10 / -10.2 | -8 / -14.8 | -0 / -9.6 | -9 / -8.9 |
| Elaborate neural network | 67 / -30.4 | 66 / -28.7 | 60 / -16.9 | 71 / -19.0 |
| Still peaks, then the elaborate network | 79 / -32.8 | 68 / -27.0 | 62 / -18.2 | 81 / -20.2 |
| Still peaks, then the gentle network | 74 / -37.1 | 61 / -26.9 | 34 / -13.3 | 73 / -18.5 |
| Gentler neural network | 43 / -29.0 | 34 / -26.5 | 14 / -11.0 | 43 / -16.0 |
<!-- results:end -->

### The plugin on other music

A plugin cannot know the loudness of the whole file, so it follows the loudness. Its networks were trained for that, on long clips in which the music changes. On 30 other pieces of music:

| | Static removed (%) | Error (dB) | Harm to clean music (dB) |
|---|---|---|---|
| Do nothing | 0 | -18.7 | none |
| Normal | 63 | -23.4 | -44.7 |
| Gentle | 45 | -20.6 | -61.7 |
| Gentler | 31 | -19.8 | -68.1 |
| Normal, 2 minutes, other music every 10 seconds | 60 | -22.2 | -39.5 |
| Gentle, 2 minutes, other music every 10 seconds | 40 | -19.8 | -59.2 |
| Gentler, 2 minutes, other music every 10 seconds | 25 | -19.0 | -63.8 |

Static removed (%) for each kind, normal / subtle static, on 24 new files each:

| Kind of static | Normal | Gentle | Gentler |
|---|---|---|---|
| Tones, 25 to 150 Hz | 50 / 42 | 38 / 35 | 22 / 19 |
| Tones, 150 Hz to 9 kHz | 62 / 63 | 57 / 49 | 43 / 38 |
| Tones, 9 to 20 kHz | 95 / 98 | 92 / 96 | 82 / 91 |
| Narrow bands | 51 / 15 | 27 / 6 | 10 / 1 |
| Wide bands | 30 / 14 | 8 / 4 | 3 / 1 |
| Noise | 58 / 38 | 53 / 29 | 25 / 10 |

### What we learnt

- **One number is not enough.** Deleting the music also removes 100% of the static. Always read static removed, error and harm together.
- **A static EQ loses a lot of music**, even when it is told every exact frequency.
- **Still peaks** is best at constant tones and weak at resonances. It hardly touches clean music on average, but its rare mistakes are large (up to 26.5 dB). One long note is a trap, because all its harmonics are "always there" too.
- **Still peaks and then a network** removes the most. Using a network twice makes the error worse.
- **What we reward in training decides everything.** The gentle network is punished for damage to the music (`--protect 0.6`), but hardly for static that is left. The gentler one is also punished for every change above 0.7 dB (`--strict 2`).
- **Gentler has no guarantee.** It almost always stays below 1 dB, but a hard limit of 1 dB removes almost nothing (5%). It runs without still peaks, which breaks the 1 dB goal by itself.
- **Subtle static is a trap.** `combined` does more damage there than the static it removes. Use `gentle`.
- **Bands stay difficult.** A boosted band looks like the normal colour of an amp. More training audio did not help.
- **Pauses need their own rule.** The networks used to forget the static in a long pause, and then cut the music. Now they go back to what they knew before the pause. Noise before the first note is forgotten too.
- **More kinds of music protect better than a bigger network.** The first networks damaged electric bass, because no training audio had any. With bass, cleaner guitars and more varied amps in the training, the gentler ones hardly touch it, and the others damage it 4 to 5 times less often. A network with twice as many numbers was no better overall, and needs twice the processor power.
- **Smaller networks are not enough.** A simpler one without a memory removed 57%, but its error was no lower than doing nothing. The last version with it is commit `df461d1`.
- **EEMD does not work here.** Its layers are an octave wide, so the static and the notes stay together.

### Known limits

- **Real songs:** on 6 of them, every network made the difference from the clean version bigger on average. The gentler ones were the least harmful. See step 5 of [Continue on another PC](#continue-on-another-pc).
- **Bass:** Gentler is the safest. Normal changes clean bass by more than 1 dB in about 4% of the moments, and Gentle in about 1%, sometimes by 20 dB or more. Do not use Variance and Covariance on bass.
- The gentler networks can still fail: in one of 24 clean pieces with unusual amps, they changed the music by about 40 dB for a moment.
- All training and test sound is made by code. A user says the plugin works quite well on real material, but there has been no careful listening test.
- Still peaks needs several seconds with different notes. It ignores resonances below 500 Hz and expects tones that never change their pitch.
- A resonance *before* the distortion is spread over many frequencies, so a cut cannot repair it.

## The test audio

`make_test_audio.py` makes 6 pieces of music (2 riffs, 2 chord pieces, 2 leads) through a random amp, speaker and room. Each has 5 versions:

| Version | What was added |
|---|---|
| `clean` | Nothing. A good method leaves it alone. |
| `steady` | 1 to 3 tones with constant level |
| `following` | 1 to 3 tones that follow the loudness of the music |
| `resonance` | 1 to 3 narrow resonances |
| `mixed` | One of each |

Each tone is 20 to 40 dB quieter than the music, can have up to 5 extra harmonics, and is tuned to a note of the piece, so the music runs into it. `test_audio/answers.json` lists what was added.

To score another tool, process the files in `test_audio/` at 48 kHz and save them in another folder **with the same names**. Then run `python measure.py that_folder/`.

## Handout: build the plugin on Windows

For the next Claude (or person). The trained networks are in the repo, so you need no graphics card and no training.

Version 0.6.0 was built on Windows 11 with Visual Studio 2022 Build Tools (MSVC 19.44) and CMake 4.5, and passed steps 4 and 5. The user runs it in Reaper. It has not been built on Linux since the new window of 0.2.0.

All commands are for PowerShell, in the folder of the repo.

### The networks in the plugin

The networks are built into the plugin, so an old VST3 keeps the old ones until you build it again. On 1 January 2027, `network.bin` (Normal) and `gentle.bin` got new networks that damage electric bass far less often. `gentler.bin` is still the one of 31 December 2026. Nothing else in the plugin changed, so keep the version number.

**To do now: build the plugin with the new Normal and Gentle networks.** When it is done and checked, change this section.

1. `git pull`, then check the files with `(Get-FileHash plugin\network.bin).Hash` and so on. They must start with:

   | File | SHA-256 |
   |---|---|
   | `network.bin` | `B8484002` |
   | `gentle.bin` | `10C9CFA1` |
   | `gentler.bin` | `1B35C653` |

2. Build as in step 3. Do **not** run `export_weights.py`: the `.bin` files in the repo are ready.
3. Do steps 4 and 5, and install it (step 6).
4. Check that the new networks are really inside: render `riff1_steady.wav` as in step 6. The new Normal removes 66% (the old one 56%), and the new Gentle 57% (the old one 45%). If you get old numbers, delete `plugin\build` and build again, and check that the DAW does not load another copy of the plugin.

### Step 1: install the tools

You need Git, CMake 3.22 or newer, 64-bit Python 3.10 to 3.13, and Visual Studio 2022 or its Build Tools with C++. Check what is there, and ask the user before you install the rest:

```
winget install Git.Git
winget install Kitware.CMake
winget install Python.Python.3.12
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Open a new terminal afterwards.

### Step 2: get the code

Use a short folder, because JUCE has long file names.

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

- The first command downloads JUCE 9.0.7. Without internet, download it yourself and add `-DJUCE_FOLDER=C:/dev/JUCE`.
- `MultiThreaded` puts the Microsoft runtime into the plugin, so it loads on every PC.
- Always build `Release`. `Debug` is probably too slow.
- On Linux, leave out `-A x64` and the runtime.

You get the plugin, a **folder** that must stay whole, in `plugin\build\DeStaticer_artefacts\Release\VST3\De-Staticer.vst3`, and the programs for step 4, `try_engine.exe` and `try_fill.exe` in `plugin\build\Release`.

### Step 4: check the engine

```
cmd /c "setup.bat < nul"
.venv\Scripts\python make_test_audio.py
.venv\Scripts\python plugin\check_engine.py plugin\build\Release\try_engine.exe
.venv\Scripts\python plugin\check_fill.py plugin\build\Release\try_fill.exe
```

| Line in the output | Expected | Must be |
|---|---|---|
| 1. Difference between C++ and Python | about -125 dB | below -80 dB |
| 2. C++, follows the loudness | 61% removed, error -23.1, harm -43.9 | about the same |
| 3. Minutes 5 to 10 | 58% removed, error -21.9, harm -43.8 | about the same |
| 3. Load for one channel | 7 to 14% on average | clearly below 50% |
| 4. At 96 kHz: difference from 48 kHz | -80 dB | below -60 dB |
| 4. Change above 20 kHz | -121 dB | below -70 dB |
| 5. Peaks / Variance / Covariance | 29 / 19 / 21% removed | about the same |

The script does not judge the load, so look at it yourself.

### Step 5: check the plugin

1. **No Microsoft runtime.** In a "Developer PowerShell for VS 2022", `VCRUNTIME140.dll` and `MSVCP140.dll` must not be in this list:

   ```
   dumpbin /dependents plugin\build\DeStaticer_artefacts\Release\VST3\De-Staticer.vst3\Contents\x86_64-win\De-Staticer.vst3
   ```

2. **[pluginval](https://github.com/Tracktion/pluginval/releases)** tests plugins like a strict DAW. Unpack it in `C:\dev`. The exit code must be 0:

   ```
   $p = Start-Process -Wait -PassThru C:\dev\pluginval.exe -RedirectStandardOutput C:\dev\pluginval.log '--strictness-level 5 C:\dev\de_staticer\plugin\build\DeStaticer_artefacts\Release\VST3\De-Staticer.vst3'
   $p.ExitCode
   ```

3. **The controls.** This must end without "BAD":

   ```
   .venv\Scripts\python -m pip install pedalboard
   .venv\Scripts\python plugin\check_plugin.py plugin\build\DeStaticer_artefacts\Release\VST3\De-Staticer.vst3
   ```

### Step 6: try it in the DAW

Close the DAW and copy the whole folder `De-Staticer.vst3` to `C:\Program Files\Common Files\VST3` (needs administrator rights). Check with the user:

- [ ] The window opens and says "Working. Delay: 142 ms" at 48 kHz. At 44.1 kHz it says "Not working", and the sound passes through unchanged.
- [ ] The track stays in time with the others, also with Bypass on.
- [ ] All controls work without clicks.
- [ ] After saving and opening the project all settings are back, also a frozen reduction, except Delta, Listen to fill and the ear.
- [ ] It works on a mono and on a stereo track.

**Measure it in the DAW.** Render these files from `test_audio\` at Strength 100%, Pause threshold -30 dB and with Auto gain off, each from its start, as 32-bit float WAV at 48 kHz with the same name, into an empty folder. Then run `.venv\Scripts\python measure.py that_folder`. It also says that 27 files are missing, which is fine. Expected, removed / error:

| File | Neural normal | Neural gentle | Neural gentler |
|---|---|---|---|
| `riff1_steady.wav` | 66% / -39.5 dB | 57% / -40.1 dB | 34% / -39.7 dB |
| `lead1_mixed.wav` | 69% / -23.2 dB | 59% / -21.0 dB | 27% / -19.7 dB |
| `chords2_clean.wav` | - / -44.3 dB | - / -59.9 dB | - / -69.6 dB |

### If something goes wrong

| Problem | Try this |
|---|---|
| "Filename too long" | Use a shorter folder, or `git config --global core.longpaths true` (ask the user first). |
| CMake finds no compiler | The C++ tools are missing, or the terminal is older than the installation. |
| CMake complains about the generator or platform | Delete `plugin\build` and start step 3 again. |
| `static_assert` about a `..._binSize` | `network.bin`, `gentle.bin` and `gentler.bin` must have exactly 102,800 bytes. |
| Compiler errors in our files | Make the smallest repair, and keep it correct for Linux too. |
| Line 1 of step 4 is above -80 dB | Do not raise the limit. Look at `Four.h` and the compiler options. Never use `/fp:fast`. |
| The load is much higher than 14% | Is it a Release build? Then look at `transform` in `Cleaner.cpp`. |
| The DAW does not show the plugin | Was the whole folder copied? Is the DAW 64-bit, and does it search this folder? |

### The code

| File in `plugin/` | What it does |
|---|---|
| `Network.h/.cpp`, `Four.h` | The network, in plain C++. Calculates four numbers at once. |
| `Cleaner.h/.cpp`, `Cleaner96.h/.cpp` | Clean one channel at 48 and at 96 kHz (with a 48 kHz copy), with a network or a finder. |
| `Finder.h/.cpp` | The methods without a network: Peaks, Variance and Covariance. |
| `Reduction.h`, `Transients.h` | What is taken away, how strong, Freeze and the auto gain, and the start of notes for Attack. |
| `Emphasis.h` | The five bands, the equalizer and the ear. |
| `Fill.h/.cpp` | The fill and the saturator. |
| `Plugin.cpp`, `Pictures.h` | The JUCE part: settings, window, heatmap, level meter, emphasis and fill. |
| `Dips.h`, `ProQ.h`, `Reaper.h` | Find the dips for Export, write the Pro-Q 4 preset, add an equalizer in Reaper. |
| `network.bin`, `gentle.bin`, `gentler.bin` | The three networks, built into the plugin. `export_weights.py` writes them after a new training. |
| `try_engine.cpp`, `check_engine.py`, `try_fill.cpp`, `check_fill.py`, `check_plugin.py` | The checks of steps 4 and 5. |

For Reaper, `reaper/run_job.py` runs `clean.py` in the background, and `plugin_settings.py` reads the frozen reduction from the data of the plugin.

- **Do not change** the plugin codes (`Dstc`, `Dst1`). The names of the settings and the order in `getStateInformation` may change until version 1.0, without any code for older projects. Then also change `stateMark`, so the plugin ignores older states, and `plugin_settings.py`, the Reaper script and `test_settings.py`. From 1.0 on, saved projects need them. Do not raise the version number for repairs and small changes.
- `amounts()`, `typical_reduction()` and `attack_gate()` in `clean.py` do the same as `Amounts` and `Reduction::look()` in `Reduction.h` and `Transients.h`, and `fill.py` does the same as `Fill.cpp`. The checks of step 4 compare the network and the fill with them.
- Ask the user before you commit or push. Do not commit `plugin/build/`.
- JUCE has its own licence (AGPL or commercial), which matters if you share the plugin. The plugin is not signed, so Windows may warn about it.

## Continue on another PC

You need Git and Python 3.10 to 3.13 on Windows or Linux. (On a Mac, change `torch==2.9.1+cpu` to `torch==2.9.1` in `requirements.txt`.)

**1. Install.** On Linux or Mac, the fourth line is `source .venv/bin/activate`.

```
git clone https://github.com/kgapost/de_staticer.git
cd de_staticer
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

For training on an NVIDIA graphics card, add:

```
python -m pip install --force-reinstall --no-deps torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

**2. Make the test audio and check that everything works**

```
python make_test_audio.py
python -m unittest
```

**3. Compare all methods.** This writes the table under [All methods compared](#all-methods-compared). EEMD makes it slow; name methods to run only those. Without `results/scores.json`, the table shows only the methods that ran on this PC.

```
python compare.py still_peaks elaborate combined
```

**4. Train** (only to change the networks). The audio needs about 60 GB of disk space and 3 to 4 hours on a PC with 32 threads. The training needs a fast graphics card with 14 GB of memory.

```
python train.py data
python train.py live-data
python train.py hard-data
python train.py static-data
python train.py more-data
```

`more-data` adds clean and distorted electric bass, guitars with less distortion, more varied amps, music with pauses and more difficult static.

The networks for files:

```
python train.py elaborate --minutes 25
python train.py elaborate --minutes 40 --start elaborate --rate 0.001 --data audio live hard --clip 12 --switch 0.25 --clean-share 0.1 --protect 0.05
python train.py elaborate --minutes 60 --start elaborate --rate 0.001 --data audio live hard static static --clip 12 --batch 2 --switch 0.25 --clean-share 0.1 --protect 0.1
python train.py gentle --minutes 40
python train.py gentle --minutes 60 --start gentle --data live hard static static
python train.py gentler --minutes 50
python train.py gentler --minutes 180 --start gentler --rate 0.0005 --data live live live hard hard hard2 static static2 varied varied bass bass crunch
python train.py elaborate --minutes 120 --start elaborate --rate 0.0005 --data live live live hard hard hard2 static static2 varied varied bass bass crunch --clip 12 --switch 0.25 --clean-share 0.1 --protect 0.1
python train.py gentle --minutes 120 --start gentle --rate 0.0005 --data live live live hard hard hard2 static static2 varied varied bass bass crunch
```

The networks for the plugin:

```
python train.py live --minutes 45
python train.py live --minutes 45 --start live --data live hard --clip 36 --batch 3 --clean-share 0.1 --protect 0.05
python train.py live --minutes 75 --start live --data live hard static static --clip 18 --batch 2 --clean-share 0.1 --protect 0.1
python train.py gentle_live --minutes 45
python train.py gentler_live --minutes 150
python train.py live --minutes 120 --start live --rate 0.0005 --data live live live hard hard hard2 static static2 varied varied bass bass crunch pauses --clip 18 --batch 2 --clean-share 0.1 --protect 0.1
python train.py gentle_live --minutes 120 --start gentle_live --rate 0.0005 --data live live live hard hard hard2 static static2 varied varied bass bass crunch pauses
python plugin/export_weights.py
```

If a training breaks (many invalid steps, or a much worse check), it goes back to the last good network and continues at half the speed.

Each training **replaces** the saved network in `models/`, unless you add `--out other_folder/name.pt`. Without `--start`, `elaborate` starts from zero, and the others continue from an earlier network. The saved networks had their first rounds with other audio, so new ones will not give exactly the same numbers.

**5. What we tried with real songs and a bigger network**

**Real songs** did not help. We trained with 20 songs, given as pairs: the same take with and without static. The new networks then removed almost nothing (0 to 2%) from the songs that were kept out of the training. About 90% of the difference between the two versions was a fixed EQ for each song, and a network that protects the music leaves that alone.

The present networks on 6 of these songs, as the difference from the clean version. Lower is better:

| | Real songs with static | The same songs, clean |
|---|---|---|
| Do nothing | -12.9 dB | no change |
| `elaborate` | -8.7 dB | -11.0 dB |
| `gentle` | -10.8 dB | -19.6 dB |
| `gentler` | -11.6 dB | -25.9 dB |
| `live` | -8.9 dB | -10.7 dB |
| `gentle_live` | -10.9 dB | -19.2 dB |
| `gentler_live` | -12.4 dB | -26.7 dB |

To try it with other songs:

1. Put them in `real_audio/clean/` and `real_audio/dirty/`, with the same file names. Git ignores this folder. `real_audio.py` explains what the files must be like.
2. `python real_audio.py` checks them, and keeps about 20% of the songs away from the training to judge the result. If all dirty files are quieter by the same amount, add for example `--louder -0.71`.
3. Add `real` to `--data` of any training.

**The bigger network** (`bigger_gentler` and `bigger_gentler_live`, 49,796 numbers) starts as an exact copy of `gentler` in a bigger body (`grow` in `neural.py`). With the new training audio it protected the music about as well as the present size, but removed less from the test files (27% instead of 34%, and 28% instead of 29% live). It learnt from another mix of the audio, so this is not only the size. It takes 28% of a processor core per channel instead of 14% (Intel Xeon Silver 4216), and the plugin cannot load it: the sizes in `Network.h` are fixed.

**How the saturation of the fill works**

- The usual tape model (Jiles-Atherton) needs a solver and [16x oversampling](https://ccrma.stanford.edu/~jatin/420/tape/TapeModel_DAFx.pdf). `fill.py` uses "play operators" (the Prandtl-Ishlinskii model): cheap, and always stable.
- ADAA (anti-aliasing with antiderivatives) was made for curves without memory. With memory, [the memory must be anti-aliased too](https://www.mdpi.com/2076-3417/10/1/20). For play operators with the curve x / sqrt(1 + x²), the integral between two samples is exact, without dividing by a tiny step.
- Aliasing at 100% drive with a loud tone of 1245 / 4186 / 7902 Hz: -78 / -56 / -49 dB with 2x and ADAA, and -68 / -37 / -32 dB with 2x alone. At 200% drive: -56 / -53 / -38 dB with 2x and ADAA, and -80 / -64 / -58 dB with 4x.

**Good next steps**

1. Listen. Compare `still_peaks`, `gentle` and `combined` in `results/`, also on real amp recordings and against soothe.
2. Improve resonances and bands, the weakest points. This probably needs a bigger network, not more training.
3. Let a network only *find* the static, and let still peaks remove it.
4. Build the plugin for Mac.
