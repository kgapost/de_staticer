// What the plugin takes away from one channel: for the pictures in the window, and for Freeze.
// The audio thread writes it. The window only reads the atomic parts. Plain C++, no JUCE.
#pragma once
#include "Network.h"
#include <algorithm>
#include <atomic>
#include <cmath>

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