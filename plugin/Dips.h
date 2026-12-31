// Turns a frozen reduction into the bells of an ordinary EQ. Plain C++, no JUCE.
#pragma once
#include "Reduction.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

struct Dip
{
    float frequency, gain, q;  // Hz, dB (below 0), and Q as FabFilter Pro-Q counts it

    // The bell of Pro-Q 4 with 12 dB/oct, in dB. Measured: it is the usual one with Q / sqrt (2).
    float at (float f) const
    {
        const float a = std::pow (10.0f, gain / 40.0f), w = f / frequency, width = w * 1.41421356f / q;
        const float middle = (1.0f - w * w) * (1.0f - w * w);
        return 10.0f * std::log10 ((middle + width * width * a * a + 1e-12f) / (middle + width * width / (a * a) + 1e-12f));
    }
};

using Curve = std::array<float, Reduction::bins>;  // reduction in dB for every frequency, 0 or more

// For an EQ with few bands: the bells that come closest to the whole curve.
inline std::vector<Dip> findDips (const Curve& wanted, int most = 4)
{
    constexpr float step = 48000.0f / 2048.0f, smallest = 1.0f;
    constexpr int bins = Reduction::bins;
    std::vector<Dip> dips;
    std::vector<Curve> parts;  // what every dip does
    std::vector<float> depths;
    Curve total {};
    std::array<bool, Reduction::bins> taken {};
    const auto draw = [&] (const Dip& d, Curve& c) { for (int b = 1; b < bins; ++b) c[(size_t) b] = -d.at ((float) b * step); };

    // The deepest place first. The width at half of the depth gives the Q.
    while ((int) dips.size() < most)
    {
        int peak = 0;
        float depth = smallest;
        for (int b = 2; b < bins - 1; ++b)
            if (const float left = wanted[(size_t) b] - total[(size_t) b]; ! taken[(size_t) b] && left > depth)
            {
                depth = left;
                peak = b;
            }
        if (peak == 0)
            break;
        const auto edge = [&] (int direction)
        {
            int b = peak;
            while (b > 1 && b < bins - 1 && wanted[(size_t) b] - total[(size_t) b] > depth / 2.0f)
                b += direction;
            return b;
        };
        const int low = edge (-1), high = edge (1), width = high - low;
        for (int b = std::max (0, low - width); b < std::min (bins, high + width); ++b)
            taken[(size_t) b] = true;  // the rest of this dip is not another one
        dips.push_back ({ (float) peak * step, -std::min (depth, 30.0f),
                          std::clamp (1.41421356f * (float) peak / (float) width, 0.3f, 40.0f) });
        depths.push_back (std::min (depth, 30.0f));
        parts.emplace_back();
        draw (dips.back(), parts.back());
        for (int b = 1; b < bins; ++b)
            total[(size_t) b] += parts.back()[(size_t) b];
    }

    // Then move all of them a little, as long as the whole curve gets closer. But they stay deep:
    // for a very narrow whistle, a flat dip would be closer to the curve and leave the whistle in.
    const auto error = [&] (size_t without, const Curve& part)
    {
        float sum = 0.0f;
        for (int b = 1; b < bins; ++b)
        {
            const float e = wanted[(size_t) b] - (total[(size_t) b] - parts[without][(size_t) b] + part[(size_t) b]);
            sum += e * e / (float) b;  // every octave counts the same
        }
        return sum;
    };
    Curve trial {};
    for (float size = 0.3f; size > 0.004f; size *= 0.6f)
        for (size_t d = 0; d < dips.size(); ++d)
            for (int what = 0; what < 3; ++what)
                for (float move : { size, -size })
                {
                    Dip other = dips[d];
                    if (what == 0)
                        other.frequency = std::clamp (other.frequency * (1.0f + 0.3f * move / other.q), 30.0f, 20000.0f);
                    else if (what == 1)
                        other.gain = std::clamp (other.gain * (1.0f + move), -30.0f, -0.9f * depths[d]);
                    else
                        other.q = std::clamp (other.q * (1.0f + move), 0.3f, 40.0f);
                    draw (other, trial);
                    if (error (d, trial) < error (d, parts[d]))
                    {
                        for (int b = 1; b < bins; ++b)
                            total[(size_t) b] += trial[(size_t) b] - parts[d][(size_t) b];
                        parts[d] = trial;
                        dips[d] = other;
                    }
                }
    std::sort (dips.begin(), dips.end(), [] (const Dip& x, const Dip& y) { return x.frequency < y.frequency; });
    return dips;
}

// For an EQ with many bands: one bell for every resonance, also the small ones.
struct Resonances
{
    std::vector<Dip> dips;  // from low to high
    int found = 0;          // in the curve, can be more than there are bands
};

inline Resonances findResonances (const Curve& curve, int most = 24)
{
    constexpr float step = 48000.0f / 2048.0f, smallest = 0.5f, deepest = 30.0f;  // Hz, dB, dB
    constexpr int bins = Reduction::bins;
    const auto peakAt = [&] (int b) { return curve[(size_t) b]; };

    // Every peak that stands out by at least half a dB: on the way to a higher place, the curve goes down that much.
    struct Peak { int bin; float height; };
    std::vector<Peak> peaks;
    for (int b = 1; b < bins - 1; ++b)
    {
        const float top = peakAt (b);
        if (top < smallest || top < peakAt (b + 1) || (b > 1 && top <= peakAt (b - 1)))
            continue;
        float valley = 0.0f;
        for (int direction : { -1, 1 })
        {
            float lowest = top;
            int i = b + direction;
            for (; i > 0 && i < bins && peakAt (i) <= top; i += direction)
                lowest = std::min (lowest, peakAt (i));
            if (i > 0 && i < bins)  // else there is no higher place on this side
                valley = std::max (valley, lowest);
        }
        if (top - valley >= smallest)
            peaks.push_back ({ b, top - valley });
    }
    std::stable_sort (peaks.begin(), peaks.end(), [] (const Peak& x, const Peak& y) { return x.height > y.height; });
    Resonances result;
    result.found = (int) peaks.size();
    peaks.resize ((size_t) std::min (most, result.found));

    // An EQ band only reaches -30 dB.
    Curve wanted;
    for (int b = 0; b < bins; ++b)
        wanted[(size_t) b] = std::min (curve[(size_t) b], deepest);
    const auto at = [&] (int b) { return wanted[(size_t) b]; };

    // The first guess, from the clearest to the smallest: what is still missing there, and how wide that is.
    struct Bell
    {
        Dip dip;
        float lowest, highest;  // it stays at its resonance
        Curve part;             // what it does
    };
    std::vector<Bell> bells;
    Curve total {};
    const auto draw = [&] (const Dip& d, Curve& c) { for (int b = 1; b < bins; ++b) c[(size_t) b] = -d.at ((float) b * step); };
    for (const auto& p : peaks)
    {
        const auto missing = [&] (int b) { return at (b) - total[(size_t) b]; };
        const float depth = std::clamp (missing (p.bin), 0.5f * std::min (p.height, deepest), deepest);
        const auto edge = [&] (int direction)
        {
            int b = p.bin;
            while (b > 1 && b < bins - 1 && missing (b) > 0.5f * depth)
                b += direction;
            return std::abs (b - p.bin);
        };
        const int near = std::max (1, std::min (edge (-1), edge (1)));
        // The exact place between the frequencies.
        const float left = at (p.bin - 1), middle = at (p.bin), right = at (p.bin + 1), bend = left - 2.0f * middle + right;
        const float place = (float) p.bin + (p.bin > 1 && bend < -1e-6f ? std::clamp (0.5f * (left - right) / bend, -0.5f, 0.5f) : 0.0f);
        const float reach = std::max (0.5f, 0.3f * (float) near);
        Bell bell { { std::max (30.0f, place * step), -depth, std::clamp (0.7f * place / (float) near, 0.3f, 40.0f) },
                    std::max (30.0f, (place - reach) * step), std::max (30.0f, (place + reach) * step), {} };
        draw (bell.dip, bell.part);
        for (int b = 1; b < bins; ++b)
            total[(size_t) b] += bell.part[(size_t) b];
        bells.push_back (bell);
    }

    // Then change all of them a little, as long as the whole curve gets closer. Every octave counts the
    // same, but the resonances themselves count more: else a flat dip would be the closest one for a
    // very narrow whistle, and leave the whistle in.
    Curve weight;
    for (int b = 1; b < bins; ++b)
        weight[(size_t) b] = 1.0f / (float) b;
    for (const auto& p : peaks)
        weight[(size_t) p.bin] += 0.1f;
    const auto error = [&] (const Curve& old, const Curve& part)
    {
        float sum = 0.0f;
        for (int b = 1; b < bins; ++b)
        {
            const float e = at (b) - (total[(size_t) b] - old[(size_t) b] + part[(size_t) b]);
            sum += e * e * weight[(size_t) b];
        }
        return sum;
    };
    Curve trial {};
    for (float size = 0.4f; size > 0.004f; size *= 0.7f)
        for (auto& bell : bells)
            for (int what = 0; what < 3; ++what)
                for (float move : { size, -size })
                {
                    Dip other = bell.dip;
                    if (what == 0)
                        other.frequency = std::clamp (other.frequency * (1.0f + 0.3f * move / other.q), bell.lowest, bell.highest);
                    else if (what == 1)
                        other.gain = std::clamp (other.gain * (1.0f + move), -deepest, -0.5f * smallest);
                    else
                        other.q = std::clamp (other.q * (1.0f + move), 0.3f, 40.0f);
                    draw (other, trial);
                    if (error (bell.part, trial) < error (bell.part, bell.part))
                    {
                        for (int b = 1; b < bins; ++b)
                            total[(size_t) b] += trial[(size_t) b] - bell.part[(size_t) b];
                        bell.part = trial;
                        bell.dip = other;
                        break;
                    }
                }
    for (const auto& bell : bells)
        result.dips.push_back (bell.dip);
    std::sort (result.dips.begin(), result.dips.end(), [] (const Dip& x, const Dip& y) { return x.frequency < y.frequency; });
    return result;
}
