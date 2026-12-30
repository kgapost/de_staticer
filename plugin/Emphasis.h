// Makes one area louder (or quieter) before the network, so it listens harder (or less) there, and does
// the exact opposite after it. Without a network in between, nothing changes, also while the settings move: the second
// filter uses the settings that the first one had for the same sample. Plain C++, no JUCE.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

struct Bell
{
    float gain = 0.0f, frequency = 1000.0f, q = 1.0f;  // gain in dB
    bool operator== (const Bell& o) const { return gain == o.gain && frequency == o.frequency && q == o.q; }

    bool isOn() const { return std::abs (gain) > 0.01f; }

    // For the picture: the gain in dB at a frequency.
    float at (float f, double rate = 48000.0) const;
};

// The usual bell filter (RBJ). At 0 dB it is flat, and then it does not touch the sound at all.
struct BellFilter
{
    BellFilter() = default;
    BellFilter (const Bell& s, double rate)
    {
        flat = ! s.isOn();
        const double a = std::pow (10.0, s.gain / 40.0);
        const double w = 2.0 * 3.14159265358979323846 * s.frequency / rate, alpha = std::sin (w) / (2.0 * s.q);
        b0 = 1.0 + alpha * a;
        b2 = 1.0 - alpha * a;
        a0 = 1.0 + alpha / a;
        a2 = 1.0 - alpha / a;
        middle = -2.0 * std::cos (w);
    }
    double b0 = 1.0, b2 = 1.0, a0 = 1.0, a2 = 1.0, middle = 0.0;
    bool flat = true;
};

inline float Bell::at (float f, double rate) const
{
    const BellFilter c (*this, rate);
    const double w = 2.0 * 3.14159265358979323846 * f / rate;
    const auto size = [w, &c] (double first, double last)
    {
        const double re = first + c.middle * std::cos (w) + last * std::cos (2.0 * w);
        const double im = c.middle * std::sin (w) + last * std::sin (2.0 * w);
        return re * re + im * im;
    };
    return (float) (10.0 * std::log10 (std::max (1e-12, size (c.b0, c.b2)) / std::max (1e-12, size (c.a0, c.a2))));
}

class Emphasis
{
public:
    static constexpr int step = 32;  // samples with the same filter

    // delay: of everything between louder() and quieter(). They must get pieces of the same size.
    Emphasis (double sampleRate, int delayInSamples, int largestPiece)
        : rate (sampleRate), delay (delayInSamples), filters ((size_t) ((delayInSamples + largestPiece) / step + 2)),
          speed (1.0f - (float) std::exp (-step / (0.02 * sampleRate))) {}

    void reset()
    {
        std::fill (filters.begin(), filters.end(), BellFilter());
        before = after = {};
        written = 0;
        started = false;
    }

    // Returns the highest peak afterwards.
    float louder (float* samples, int count, const Bell& wanted)
    {
        float peak = 0.0f;
        for (int i = 0; i < count; ++i, ++written)
        {
            if (written % step == 0)
                filters[slot (written)] = follow (wanted);
            const auto& f = filters[slot (written)];
            const double x = samples[i];
            const double y = f.flat ? x : (f.b0 * x + f.middle * (before.x1 - before.y1) + f.b2 * before.x2 - f.a2 * before.y2) / f.a0;
            before.add (x, y);
            samples[i] = (float) y;
            peak = std::max (peak, std::abs (samples[i]));
        }
        return peak;
    }

    // Call it after louder(), with the piece that came out of the network.
    void quieter (float* samples, int count)
    {
        for (int i = 0; i < count; ++i)
        {
            const long long time = written - count + i - delay;  // when louder() had this sample
            const BellFilter none;
            const auto& f = time < 0 ? none : filters[slot (time)];
            const double y = samples[i];
            const double x = f.flat ? y : (f.a0 * y + f.middle * (after.y1 - after.x1) + f.a2 * after.y2 - f.b2 * after.x2) / f.b0;
            after.add (x, y);
            samples[i] = (float) x;
        }
    }

private:
    struct Past
    {
        void add (double x, double y) { x2 = x1; x1 = x; y2 = y1; y1 = y; }
        double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;  // x: the normal sound, y: with emphasis
    };

    size_t slot (long long time) const { return (size_t) (time / step) % filters.size(); }

    // Moves to new settings in about 50 ms, so there is no click.
    const BellFilter& follow (const Bell& wanted)
    {
        if (started && now == wanted)
            return current;
        const auto near = [this] (float from, float to, float close)
        {
            const float next = from + speed * (to - from);
            return ! started || std::abs (to - next) < close ? to : next;
        };
        now.gain = near (now.gain, wanted.gain, 0.005f);
        now.frequency = std::exp (near (std::log (now.frequency), std::log (wanted.frequency), 0.0005f));
        now.q = std::exp (near (std::log (now.q), std::log (wanted.q), 0.001f));
        if (std::abs (now.frequency - wanted.frequency) < 0.001f * wanted.frequency) now.frequency = wanted.frequency;
        if (std::abs (now.q - wanted.q) < 0.002f * wanted.q) now.q = wanted.q;
        started = true;
        current = BellFilter (now, rate);
        return current;
    }

    double rate;
    int delay;
    std::vector<BellFilter> filters;  // of the last samples, one for every step
    float speed;
    Past before, after;
    Bell now;
    BellFilter current;
    long long written = 0;
    bool started = false;
};
