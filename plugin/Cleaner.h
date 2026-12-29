// Cleans one channel of live audio at 48 kHz with the network. Plain C++, no JUCE.
#pragma once
#include "Network.h"
#include "Reduction.h"
#include <complex>
#include <vector>

class Cleaner
{
public:
    static constexpr int rate = 48000;
    static constexpr int window = 2048, hop = 1024;
    // One window, plus one hop in which the work is spread out evenly.
    static constexpr int delay = window + hop;

    explicit Cleaner (const float* weights);
    void reset();
    void process (float* samples, int count);

    // How much of every correction is applied, in dB: 0 = nothing, 1 = all of it.
    void setStrength (float s) { strength = s; }

    // Sound this much quieter than the music is a pause: it is cleaned, but not learnt from.
    void setPause (float db);

    // Only reduce between these two frequencies. It fades out over a third of an octave outside
    // of them. 30 Hz and 20 kHz mean no limit.
    void setRange (float low, float high);

    // Freeze: apply the typical reduction of the last seconds from now on, whatever is played.
    void setFreeze (bool f)
    {
        frozen = f;
        if (! f && reduction != nullptr && reports)
            reduction->holding = false;
    }

    // Where to keep the reduction. Of two engines that share one, only one may report to it.
    void setReduction (Reduction* r, bool report) { reduction = r; reports = report; }

    // For tests: use this volume all the time instead of following the loudness.
    void setFixedVolume (float v) { fixedVolume = v; }

private:
    void startBlock();
    void finishBlock();
    void workUntil (int position);
    void updateVolume();
    void notice (bool music);
    void transform (bool inverse);
    void correct();

    Network network;
    std::vector<float> shape, input, mix, ready;
    std::vector<std::complex<float>> spectrum, twiddle;
    float re[Network::bins] {}, im[Network::bins] {};
    int position = 0, nextStep = 0, costDone = 0, costTotal = 0;
    bool odd = false, silent = true, finished = true;
    float volume = 0.0f, fixedVolume = 0.0f, strength = 1.0f, pauseDb = -30.0f;
    double power = 0.0, quietPart = 1e-3;
    int powerBlocks = 0, quietBlocks = 0;
    float part[Network::bins];  // how much of the reduction every frequency gets
    float lowest = 30.0f, highest = 20000.0f;
    Reduction* reduction = nullptr;
    bool reports = false, frozen = false;
};
