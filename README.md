# de_staticer

Remove static resonances from audio without hurting the music.

**Status:** the first removal method works on our test audio. See [First results](#first-results). The neural network and EEMD are not built yet, so the comparison table is still an expectation.

## The problem

Some audio, such as the output of VST guitar amps, has narrow frequencies that ring or whistle. The notes move, but these frequencies stay in the same place. That is why they sound "static".

They are hard to remove because they often overlap with the notes. If you cut the whole frequency area, you also cut useful sound.

"Static" can mean two different things, and each needs a different fix:

| Type | What happens | Best kind of fix |
|---|---|---|
| **Added tone** | A whine or hum sits on top of the signal, even when nobody plays. | Estimate the tone and subtract it. |
| **Resonance** | The amp or cabinet boosts a narrow frequency. It is loud only when the notes excite it. | Turn that frequency down by the same amount it was boosted. |

## Why not just use EQ?

- **Static EQ** cuts all the time. This works well for a resonance that never changes, if the cut matches the boost exactly. It works badly if the cut is too deep, or if there is an added tone under the notes. Finding many exact cuts by hand is also slow.
- **Dynamic EQ** cuts only when the frequency gets loud, but a loud note can trigger it too.
- **Resonance suppressors** such as soothe2 and soothe3 find and reduce peaks automatically. They are the ones to beat.

Our main idea is to use **time**. A note's harmonics move when the note changes. A static resonance does not. So we look for narrow peaks that stay in place while the music moves.

## Approaches we will try

### 1. Persistence detector + matched cut (built: `still_peaks.py`)

1. Split the audio into short time and frequency blocks.
2. Find tones that are always there with the same level. Subtract them.
3. Compare each harmonic with its neighbours at the same moment, over many different notes. Do the same for the quiet background between the harmonics.
4. If several notes agree that one frequency is always too loud, apply an exactly opposite EQ there.
5. If the audio is one long note, do not cut any resonance. There is no way to be sure.

Finding the peaks needs a few seconds of audio. After that, the cuts can run with very little delay.

### 2. Neural network

Train a network on pairs of audio:

- **Target:** clean, moving notes with harmonics and a little noise.
- **Input:** the same audio with static problems added after the distortion.

The input must include **both** types: added sine tones and narrow resonant filters. With only constant sine tones, the network would mostly learn to remove hum. We also need real guitar and amp recordings, not only synthetic sound.

The network can output clean audio directly, or it can only control the cuts from approach 1. We will start with the second option, because it is less likely to create strange sounds.

### 3. EEMD (experiment)

EEMD splits a signal into layers, from fast to slow movement. The idea is to find the layer with the resonance, then remove it or make it less static with wow and flutter, and add the layers back together.

The main risk is that EEMD does not make one layer per resonance. Tones that are close in frequency [end up in the same layer](https://arxiv.org/abs/1709.05547), so notes and resonance can stay mixed. EEMD is also slow, because it repeats the split many times with added noise.

Wow and flutter does not remove the problem. It turns a steady ring into a wobbling one. It may still sound nicer, so we will test it as an optional effect with every approach.

## Expected comparison

| | Persistence + cut | Neural network | EEMD |
|---|---|---|---|
| **Sound quality** | Good, predictable | Possibly the best, if the training data is good | Risk of damaging the notes |
| **Accuracy** | High for resonances that stay fixed | Best chance in difficult overlaps | Low when frequencies are close |
| **Speed** | Fastest | Medium, and needs training | Slowest |
| **Real time** | Yes | Yes, with a small network | Not practical for now |

- **Real-time networks exist.** [DeepFilterNet](https://arxiv.org/abs/2305.08227), made for speech, runs in real time on a laptop CPU with 40 ms of delay. That is fine for mixing, but too much for playing live.
- **Real-time EMD exists too.** [Online EMD](https://sigport.org/documents/online-empirical-mode-decomposition) works on a sliding window. We have not found a ready real-time EEMD for audio.

## First results

Scores of `still_peaks.py` on the test audio. "Do nothing" always scores 0 for `removed`.

| Case | Problem removed (dB) | Music lost nearby (dB) | What it found |
|---|---|---|---|
| Clean music (all three) | - | - | Nothing, and it changed nothing |
| Riff, tones | 22.5 | -35.1 | 3 of 3 |
| Riff, resonances | 4.7 | -23.2 | 2 of 3 |
| Riff, both | 7.7 | -24.0 | 5 of 6 |
| Chords, tones | 43.9 | -44.4 | 3 of 3 |
| Chords, resonances | 22.8 | -20.0 | 3 of 3 |
| Chords, both | 25.9 | -24.1 | 6 of 6 |
| Long note, tones | 14.3 | -10.5 | 3 of 3 |
| Long note, resonances | 0.0 | -65.2 | 0 of 3 (left alone on purpose) |
| Resonances before the amp | 0 to 2 | about -20 | Finds some, but cannot repair them |

One missed problem limits the `removed` score to about 5 dB, even if the other two are fixed well.

What does not work well yet:

- It misses many resonances, mostly low or weak ones. It does not look for any below 500 Hz.
- The width of a cut is only a rough estimate. Sometimes it is too wide and also turns down some music.
- It needs different notes. Twelve seconds is short, and more music should help.
- It only finds tones that never change in level or pitch.
- It reads the whole file first, so it is not a real-time plugin yet. The cuts themselves add no delay.
- It has only been tested on sound made by code. We still need real amp recordings.

## How we will compare them

We add known resonances to clean audio, so we know the right answer. Then we check:

1. How much of the resonance is gone.
2. How much of the clean music was changed.
3. Speed and delay.
4. Blind listening tests, including against soothe.

### Try it

You need Python and NumPy.

```
python make_test_audio.py        # makes the audio in test_audio/
python measure.py                # scores "do nothing", the starting point
python still_peaks.py            # cleans the test audio into results/still_peaks/
python measure.py results/still_peaks/    # scores the cleaned files
python -m unittest               # checks the scores themselves (takes a few minutes)
```

To clean your own WAV files, use `python still_peaks.py my_audio/ my_output/`. The output is mono for now.

To score any other tool, even a plugin in a DAW, process the files in `test_audio/` and save the results in another folder **with the same file names**, at 48 kHz. Then run `python measure.py` with that folder.

There are three clean sounds: a moving riff, power chords and one long held note. Each comes in five versions:

| Version | What was added |
|---|---|
| `clean` | Nothing. A good method leaves it alone. |
| `tone` | Three constant tones |
| `resonance` | Three narrow resonances after the amp |
| `both` | The tones and the resonances |
| `before_amp` | The resonances before the distortion (hard case) |

The scores are in dB:

| Score | Meaning | Better |
|---|---|---|
| `removed` | How much of the problem is gone. 0 means nothing. | Higher |
| `lost` | Music cut away around the problem. 0 means all of it. | Lower |
| `damage` | Change to the music everywhere else. | Lower |
| `delay` | How late the output is, in ms. It is corrected before scoring. | Lower |

Always read `removed` and `lost` together. Deleting the whole area removes the problem, but it also deletes the music. Compare with the "do nothing" scores too, because the problems themselves already change the sound a little.

The guitar and amp sounds are made by code. They are good for comparing methods, but we still need real recordings.

## Known hard cases

- **A long held note at the same frequency as the resonance.** From a short clip, nobody can tell them apart. We need to hear other notes too.
- **A resonance before the distortion.** The distortion spreads it into new frequencies that move with the notes, so a simple cut cannot undo it.

## Plan

1. ~~Build the test audio and the measurements.~~ Done.
2. ~~Build approach 1 as the baseline.~~ Done. Next, test it on real recordings and against soothe.
3. Try EEMD on the same test audio.
4. Train a small network that controls the cuts.
5. Turn the winner into a real-time plugin.
