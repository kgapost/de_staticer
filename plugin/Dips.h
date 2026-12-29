// Finds the few bells of an ordinary EQ that come closest to a frozen reduction. Plain C++, no JUCE.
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

inline std::vector<Dip> findDips (const Curve& wanted, int most = 3)
{
    constexpr float step = 48000.0f / 2048.0f, smallest = 3.0f;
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
