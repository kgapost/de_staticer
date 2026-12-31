// What the plugin takes away from one channel: for the pictures in the window, for Freeze and for the
// auto gain. The audio thread writes it. The window only reads the atomic parts. Plain C++, no JUCE.
#pragma once
#include "Emphasis.h"
#include "Network.h"
#include <algorithm>
#include <array>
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

// What the settings do at every frequency. amounts() in clean.py is the same.
struct Amounts
{
    static constexpr int bins = Network::bins;
    Amounts() { set (1.0f, 30.0f, 20000.0f, normalBands()); }

    void set (float newStrength, float newLow, float newHigh, const Bands& newBands)
    {
        if (ready && newStrength == strength && newLow == low && newHigh == high && newBands == bands)
            return;
        ready = true;
        strength = newStrength;
        low = newLow;
        high = newHigh;
        bands = newBands;
        std::array<BandFilter, std::tuple_size<Bands>::value> filters;
        for (size_t b = 0; b < filters.size(); ++b)
            filters[b] = BandFilter (bands[b], 48000.0);
        for (int b = 0; b < bins; ++b)
        {
            const double c = std::cos (2.0 * BandFilter::pi * b / 2048.0);
            double power = 1.0;
            for (const auto& f : filters)
                power *= f.powerAt (c);
            equalizer[b] = (float) power;
            wanted[b] = strength * (float) std::sqrt (power);  // +6 dB: twice as strong
            applied[b] = wanted[b] * partInRange ((float) b * 48000.0f / 2048.0f, low, high);
        }
    }

    float applied[bins];    // what every correction in dB is multiplied by
    float wanted[bins];     // the same without the limits
    float equalizer[bins];  // how much louder the power gets with the emphasis as an equalizer

private:
    float strength = 1.0f, low = 30.0f, high = 20000.0f;
    Bands bands = normalBands();
    bool ready = false;
};

struct Reduction
{
    Reduction() { std::fill (applied, applied + bins, 1.0f); }

    static constexpr int bins = Network::bins;
    static constexpr int rows = 64;           // blocks the window can be late
    static constexpr int historyBlocks = 140; // Freeze looks at about 3 seconds
    static constexpr int refreshed = bins / 8; // frequencies that are looked at again after every block
    static constexpr int neededBlocks = 47;   // and needs at least 1 second of sound

    // What the network wants to do with a frequency in this block, and how loud the frequency was before.
    void learn (int b, float db, float powerBefore)
    {
        history[b][place] = db;
        loud[b][place] = powerBefore;
    }
    void learnt (const float* amounts, float volume)
    {
        place = (place + 1) % historyBlocks;
        heard = std::min (heard + 1, 100000);
        loudness = volume;
        for (int i = 0; i < refreshed; ++i)  // a few at a time, so no block takes long
        {
            look (next, amounts);
            next = (next + 1) % bins;
        }
    }

    // Call it for all channels before they work. All of them freeze at the same moment. A channel that
    // has not heard enough (one side was silent) gets the reduction of the other one.
    template <size_t n>
    static void freeze (std::array<Reduction, n>& channels, int count, bool wanted, const float* amounts)
    {
        const Reduction* good = nullptr;
        for (int c = 0; c < count; ++c)
        {
            auto& r = channels[(size_t) c];
            if (! wanted)
                r.holding = false;
            else if (! r.holding && r.heard >= neededBlocks)
            {
                for (int b = 0; b < bins; ++b)
                {
                    r.look (b, amounts);
                    r.held[b] = std::clamp (std::pow (10.0f, r.typical[b].load (std::memory_order_relaxed) / -20.0f), 0.001f, 1.0f);
                    r.heldPower[b] = r.power[b].load (std::memory_order_relaxed);
                }
                r.holding = true;
            }
            if (r.holding)
                good = &r;
        }
        for (int c = 0; good != nullptr && c < count; ++c)
            if (auto& r = channels[(size_t) c]; ! r.holding)
            {
                for (int b = 0; b < bins; ++b)
                {
                    r.held[b] = good->held[b].load();
                    r.heldPower[b] = 0.0f;
                }
                r.holding = true;
            }
    }

    // What the curve in the window shows, in dB, before the amounts.
    float shown (int b) const
    {
        return holding ? -20.0f * std::log10 (std::max (0.001f, held[b].load (std::memory_order_relaxed)))
                       : typical[b].load (std::memory_order_relaxed);
    }
    float powerOf (int b) const { return (holding ? heldPower : power)[b].load (std::memory_order_relaxed); }

    std::atomic<float> typical[bins] {};      // in dB
    std::atomic<float> power[bins] {};        // the average loudness of every frequency in the same time

    std::atomic<float> held[bins] {};         // the frozen EQ
    std::atomic<float> heldPower[bins] {};
    std::atomic<bool> holding { false };
    float applied[bins];                      // the frozen EQ with the amounts, for the fill
    std::atomic<float> row[rows][bins] {};    // reduction in dB, newest at (written - 1) % rows
    std::atomic<unsigned> written { 0 };
    std::atomic<float> level { -100.0f };     // of the input, in dB compared to the music
    int heard = 0;

private:
    // The typical reduction of a frequency: the one fixed EQ that leaves it exactly as loud as it was in
    // the last seconds, with the amounts of now. So Freeze keeps the tone that one hears. The loud
    // moments count the most, like for the ear. typical_reduction() in clean.py does the same.
    void look (int b, const float* amounts)
    {
        const int count = std::min (heard, historyBlocks);
        const float amount = amounts != nullptr ? std::max (0.05f, amounts[b]) : 1.0f;
        const float down = -0.230258509f * amount, up = -0.230258509f * std::min (1.0f, amount);
        float before = 0.0f, after = 0.0f;
        for (int i = 0; i < count; ++i)
        {
            const float db = history[b][i], p = loud[b][i];
            before += p;
            after += p * std::exp (db * (db > 0.0f ? down : up));
        }
        const float db = before > 0.0f && after > 0.0f ? -10.0f * std::log10 (after / before) / amount : 0.0f;
        typical[b].store (std::clamp (db, 0.0f, 60.0f), std::memory_order_relaxed);
        power[b].store (before / ((float) std::max (1, count) * std::max (1e-12f, loudness * loudness)), std::memory_order_relaxed);
    }

    float history[bins][historyBlocks] {};    // reduction in dB, before the amounts
    float loud[bins][historyBlocks] {};
    float loudness = 1.0f;                    // the volume that the network gets
    int place = 0, next = 0;
};

// How much louder a frequency counts for the ear, about like in LUFS.
inline float earWeight (int b)
{
    const float f = (float) b * 48000.0f / 2048.0f, low = f * f / (f * f + 38.0f * 38.0f), high = std::pow (f / 1500.0f, 4.0f);
    return low * low * (1.0f + 2.5f * high) / (1.0f + high);
}

// The auto gain: what makes the result as loud as the input was. 0 if nothing is known yet.
// All channels get the same, so the stereo picture does not move.
template <size_t n>
float makeupGain (const std::array<Reduction, n>& channels, int count, const Amounts& amounts, bool asEqualizer)
{
    static const auto weights = []
    {
        std::array<float, Reduction::bins> w;
        for (int b = 0; b < Reduction::bins; ++b)
            w[(size_t) b] = earWeight (b);
        return w;
    }();
    float before = 0.0f, after = 0.0f;
    for (int c = 0; c < count; ++c)
        for (int b = 0; b < Reduction::bins; ++b)
        {
            const auto& r = channels[(size_t) c];
            const float p = r.powerOf (b) * weights[(size_t) b];
            before += p;
            after += p * (asEqualizer ? amounts.equalizer[b] : std::exp (-0.230258509f * r.shown (b) * amounts.applied[b]));
        }
    return before > 0.0f && after > 0.0f ? std::clamp (std::sqrt (before / after), 0.25f, 4.0f) : 0.0f;
}
