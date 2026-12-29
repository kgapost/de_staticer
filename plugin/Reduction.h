// What the plugin takes away from one channel: for the pictures in the window, and for Freeze.
// The audio thread writes it. The window only reads the atomic parts. Plain C++, no JUCE.
#pragma once
#include "Network.h"
#include <algorithm>
#include <atomic>
#include <cmath>

// How much of the reduction a frequency gets. Outside of low and high it fades out over a third
// of an octave. 30 Hz and 20 kHz mean no limit.
inline float partInRange (float frequency, float low, float high)
{
    const float f = std::max (1.0f, frequency);
    const float below = low > 30.0f ? 3.0f * std::log2 (low / f) : 0.0f;
    const float above = high < 20000.0f ? 3.0f * std::log2 (f / high) : 0.0f;
    return std::clamp (1.0f - below, 0.0f, 1.0f) * std::clamp (1.0f - above, 0.0f, 1.0f);
}

struct Reduction
{
    static constexpr int bins = Network::bins;
    static constexpr int rows = 64;           // blocks the window can be late
    static constexpr int averageBlocks = 140; // Freeze holds the average of about 3 seconds
    static constexpr int neededBlocks = 47;   // and needs at least 1 second of sound

    // The average is taken in dB, like the curve in the window. An average of the power would only
    // see the loud notes, and would let the static back in.
    void learn (int b, float db)
    {
        average[b] += std::max (1.0f / averageBlocks, 1.0f / (float) (heard + 1)) * (db - average[b]);
    }
    void learnt() { heard = std::min (heard + 1, 100000); }

    void hold()
    {
        for (int b = 0; b < bins; ++b)
            held[b] = std::clamp (std::pow (10.0f, average[b] / -20.0f), 0.001f, 1.0f);
        holding = true;
    }

    float average[bins] {};  // reduction in dB, before Strength and the range
    int heard = 0;

    std::atomic<float> held[bins] {};         // the frozen EQ
    std::atomic<bool> holding { false };
    std::atomic<float> row[rows][bins] {};    // reduction in dB, newest at (written - 1) % rows
    std::atomic<unsigned> written { 0 };
    std::atomic<float> level { -100.0f };     // of the input, in dB compared to the music
};