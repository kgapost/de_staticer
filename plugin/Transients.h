// Finds the start of notes, and says when their first moment must pass without reduction.
// It never opens before the note: the static would be heard alone in the gap, like a click.
// Plain C++, no JUCE.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

class Transients
{
public:
    void prepare (double rate, int delay)
    {
        fired.assign ((size_t) delay, 0);
        const auto smooth = [rate] (double seconds) { return (float) (1.0 - std::exp (-1.0 / (seconds * rate))); };
        lowPart = smooth (1.0 / (2.0 * 3.14159265358979 * 3000.0));  // a pick stands out most above 3 kHz
        fall = 1.0f - smooth (0.02);
        follow = smooth (0.03);
        rest = (int) (0.05 * rate);
        opening = (int) (0.002 * rate);
        close = (float) (1.0 / (0.015 * rate));
        reset();
    }

    void reset()
    {
        std::fill (fired.begin(), fired.end(), (char) 0);
        low[0] = low[1] = peak = usual = 0.0f;
        place = waiting = passing = 0;
        armed = true;
        gate = 1.0f;
    }

    // Returns how much of the reduction to apply, for the sound that leaves the plugin now.
    // All channels share it, so the stereo picture does not move. hold = 0 switches it off.
    float next (const float* const* channels, int numChannels, int i, int hold)
    {
        float loudest = 0.0f;
        for (int c = 0; c < std::min (numChannels, 2); ++c)
        {
            low[c] += lowPart * (channels[c][i] - low[c]);
            loudest = std::max (loudest, std::abs (channels[c][i] - low[c]));
        }
        peak = std::max (loudest, peak * fall);
        usual += follow * (peak - usual);
        waiting = std::max (0, waiting - 1);
        const bool start = armed && waiting == 0 && peak > 1.6f * usual && peak > 0.001f;
        if (start)
        {
            armed = false;
            waiting = rest;
        }
        else if (peak < 1.3f * usual || peak <= 0.001f)
            armed = true;

        const bool now = fired[(size_t) place] != 0;
        fired[(size_t) place] = start;
        place = (place + 1) % (int) fired.size();
        if (now && hold > 0)
            passing = opening + hold;
        if (hold <= 0)
            passing = 0;
        gate = passing > 0 ? std::max (0.0f, gate - 1.0f / (float) opening) : std::min (1.0f, gate + close);
        passing = std::max (0, passing - 1);
        return gate * gate * (3.0f - 2.0f * gate);  // round corners
    }

private:
    std::vector<char> fired;
    float low[2] {}, peak = 0.0f, usual = 0.0f, gate = 1.0f;
    float lowPart = 0.0f, fall = 0.0f, follow = 0.0f, close = 0.0f;
    int opening = 1, rest = 0, place = 0, waiting = 0, passing = 0;
    bool armed = true;
};