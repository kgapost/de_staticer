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
    static constexpr int historyBlocks = 140; // Freeze looks at about 3 seconds
    static constexpr int refreshed = bins / 8; // frequencies that are looked at again after every block
    static constexpr int neededBlocks = 47;   // and needs at least 1 second of sound

    // The typical reduction of a frequency: it was stronger for a quarter of the time. The average
    // is too weak, because the network does little between the notes. The strongest moments are
    // too strong, because they also have the mistakes. The window shows the same curve.
    void learn (int b, float db) { history[b][place] = db; }
    void learnt()
    {
        place = (place + 1) % historyBlocks;
        heard = std::min (heard + 1, 100000);
        const int count = std::min (heard, historyBlocks);
        for (int i = 0; i < refreshed; ++i)  // a few at a time, so no block takes long
        {
            float sorted[historyBlocks];
            std::copy (history[next], history[next] + count, sorted);
            std::nth_element (sorted, sorted + count * 3 / 4, sorted + count);
            typical[next].store (sorted[count * 3 / 4], std::memory_order_relaxed);
            next = (next + 1) % bins;
        }
    }

    void hold()
    {
        for (int b = 0; b < bins; ++b)
            held[b] = std::clamp (std::pow (10.0f, typical[b].load (std::memory_order_relaxed) / -20.0f), 0.001f, 1.0f);
        holding = true;
    }

    // What the curve in the window shows, in dB, before Strength and the range.
    float shown (int b) const
    {
        return holding ? -20.0f * std::log10 (std::max (0.001f, held[b].load (std::memory_order_relaxed)))
                       : typical[b].load (std::memory_order_relaxed);
    }

    float history[bins][historyBlocks] {};    // reduction in dB, before Strength and the range
    int heard = 0, place = 0, next = 0;
    std::atomic<float> typical[bins] {};

    std::atomic<float> held[bins] {};         // the frozen EQ
    std::atomic<bool> holding { false };
    std::atomic<float> row[rows][bins] {};    // reduction in dB, newest at (written - 1) % rows
    std::atomic<unsigned> written { 0 };
    std::atomic<float> level { -100.0f };     // of the input, in dB compared to the music
};