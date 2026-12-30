// An equalizer in front of the network, so it listens harder (or less) to some areas, and the exact
// opposite after it. Without a network in between, nothing changes, also while the settings move: the
// second one uses the filters that the first one had for the same sample. Plain C++, no JUCE.
// emphasize() in clean.py has the same filters. Change them together.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

struct Band
{
    enum Kind { lowShelf, bell, highShelf };
    Kind kind = bell;
    float gain = 0.0f, frequency = 1000.0f, q = 1.0f;  // gain in dB. A shelf has half of it at its frequency.
    bool operator== (const Band& o) const { return kind == o.kind && gain == o.gain && frequency == o.frequency && q == o.q; }

    bool isOn() const { return std::abs (gain) > 0.01f; }
};

using Bands = std::array<Band, 5>;

// The bands as they are at first: equally spaced in the picture, from 30 Hz to 20 kHz.
inline Bands normalBands()
{
    return { { { Band::lowShelf, 0.0f, 89.0f, 0.7f }, { Band::bell, 0.0f, 262.0f, 1.0f }, { Band::bell, 0.0f, 775.0f, 1.0f },
               { Band::bell, 0.0f, 2290.0f, 1.0f }, { Band::highShelf, 0.0f, 6770.0f, 0.7f } } };
}
inline bool isOn (const Bands& bands)
{
    return std::any_of (bands.begin(), bands.end(), [] (const Band& b) { return b.isOn(); });
}

// The usual filters (RBJ). At 0 dB they are flat, and then they do not touch the sound at all.
struct BandFilter
{
    BandFilter() = default;
    BandFilter (const Band& s, double rate)
    {
        flat = ! s.isOn();
        const double a = std::pow (10.0, s.gain / 40.0), w = 2.0 * pi * s.frequency / rate;
        const double c = std::cos (w), alpha = std::sin (w) / (2.0 * s.q);
        if (s.kind == Band::bell)
        {
            b0 = 1.0 + alpha * a;
            b2 = 1.0 - alpha * a;
            a0 = 1.0 + alpha / a;
            a2 = 1.0 - alpha / a;
            b1 = a1 = -2.0 * c;
            return;
        }
        const double way = s.kind == Band::lowShelf ? 1.0 : -1.0, slope = 2.0 * std::sqrt (a) * alpha;
        b0 = a * (a + 1.0 - way * (a - 1.0) * c + slope);
        b1 = way * 2.0 * a * (a - 1.0 - way * (a + 1.0) * c);
        b2 = a * (a + 1.0 - way * (a - 1.0) * c - slope);
        a0 = a + 1.0 + way * (a - 1.0) * c + slope;
        a1 = way * -2.0 * (a - 1.0 + way * (a + 1.0) * c);
        a2 = a + 1.0 + way * (a - 1.0) * c - slope;
    }

    // For the picture: the gain in dB at a frequency.
    float at (float f, double rate = 48000.0) const
    {
        if (flat)
            return 0.0f;
        const double w = 2.0 * pi * f / rate;
        const auto size = [w] (double first, double second, double third)
        {
            const double re = first + second * std::cos (w) + third * std::cos (2.0 * w);
            const double im = second * std::sin (w) + third * std::sin (2.0 * w);
            return std::max (1e-12, re * re + im * im);
        };
        return (float) (10.0 * std::log10 (size (b0, b1, b2) / size (a0, a1, a2)));
    }

    static constexpr double pi = 3.14159265358979323846;
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a0 = 1.0, a1 = 0.0, a2 = 0.0;
    bool flat = true;
};

// A part of the way from one setting to another. In about 50 ms it is there, so there is no click.
inline Band closer (const Band& from, const Band& to, float speed)
{
    const auto move = [speed] (float a, float b, float close)
    {
        const float next = a + speed * (b - a);
        return std::abs (b - next) < close ? b : next;
    };
    const auto moveOctaves = [&move] (float a, float b)
    {
        const float next = std::exp (move (std::log (a), std::log (b), 0.0f));
        return std::abs (next - b) < 0.001f * b ? b : next;
    };
    return { to.kind, move (from.gain, to.gain, 0.005f), moveOctaves (from.frequency, to.frequency), moveOctaves (from.q, to.q) };
}

struct Past
{
    void add (double x, double y) { x2 = x1; x1 = x; y2 = y1; y1 = y; }
    double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;  // x: before the filter, y: after it
};

class Emphasis
{
public:
    static constexpr int step = 32;  // samples with the same filters

    // delay: of everything between louder() and quieter(). They must get pieces of the same size.
    Emphasis (double sampleRate, int delayInSamples, int largestPiece)
        : rate (sampleRate), delay (delayInSamples), filters ((size_t) ((delayInSamples + largestPiece) / step + 2)),
          speed (1.0f - (float) std::exp (-step / (0.02 * sampleRate))) {}

    void reset()
    {
        std::fill (filters.begin(), filters.end(), Filters());
        before = after = {};
        written = 0;
        started = false;
    }

    // Returns the highest peak afterwards.
    float louder (float* samples, int count, const Bands& wanted)
    {
        float peak = 0.0f;
        for (int i = 0; i < count; ++i, ++written)
        {
            if (written % step == 0)
                filters[slot (written)] = follow (wanted);
            const auto& all = filters[slot (written)];
            double v = samples[i];
            for (size_t b = 0; b < all.size(); ++b)
            {
                const auto& f = all[b];
                auto& p = before[b];
                const double x = v;
                if (! f.flat)
                    v = (f.b0 * x + f.b1 * p.x1 + f.b2 * p.x2 - f.a1 * p.y1 - f.a2 * p.y2) / f.a0;
                p.add (x, v);
            }
            samples[i] = (float) v;
            peak = std::max (peak, std::abs (samples[i]));
        }
        return peak;
    }

    // Call it after louder(), with the piece that came out of the network.
    void quieter (float* samples, int count)
    {
        const Filters none;
        for (int i = 0; i < count; ++i)
        {
            const long long time = written - count + i - delay;  // when louder() had this sample
            const auto& all = time < 0 ? none : filters[slot (time)];
            double v = samples[i];
            for (size_t b = all.size(); b-- > 0;)  // the last band was added last, so it goes first
            {
                const auto& f = all[b];
                auto& p = after[b];
                const double y = v;
                if (! f.flat)
                    v = (f.a0 * y + f.a1 * p.y1 + f.a2 * p.y2 - f.b1 * p.x1 - f.b2 * p.x2) / f.b0;
                p.add (v, y);
            }
            samples[i] = (float) v;
        }
    }

private:
    using Filters = std::array<BandFilter, std::tuple_size<Bands>::value>;

    size_t slot (long long time) const { return (size_t) (time / step) % filters.size(); }

    const Filters& follow (const Bands& wanted)
    {
        for (size_t b = 0; b < wanted.size(); ++b)
            if (! started || ! (now[b] == wanted[b]))
            {
                now[b] = started ? closer (now[b], wanted[b], speed) : wanted[b];
                current[b] = BandFilter (now[b], rate);
            }
        started = true;
        return current;
    }

    double rate;
    int delay;
    std::vector<Filters> filters;  // of the last samples, one set for every step
    float speed;
    std::array<Past, std::tuple_size<Bands>::value> before, after;
    Bands now = normalBands();
    Filters current;
    long long written = 0;
    bool started = false;
};

// Lets one hear only the area of one band: what is around a bell, or below or above a shelf.
class Preview
{
public:
    explicit Preview (double sampleRate) : rate (sampleRate), speed (1.0f - (float) std::exp (-step / (0.02 * sampleRate))) {}
    void reset() { *this = Preview (rate); }

    // Replaces "samples" by the area of the band in "source". wanted: the number of the band, or -1 for none.
    void process (const float* source, float* samples, int count, int wanted, const Bands& bands)
    {
        for (int i = 0; i < count; ++i)
        {
            if (wanted < 0 && amount <= 0.0f)
                return;
            // To another band it goes through silence, not through the whole sound.
            const bool other = wanted >= 0 && wanted != band;
            if (other && (amount <= 0.0f || open <= 0.0f))
            {
                band = wanted;
                past = {};
                time = 0;
            }
            fade (open, other && wanted != band ? 0.0f : 1.0f);
            fade (amount, wanted >= 0 ? 1.0f : 0.0f);
            if (time++ % step == 0)
            {
                now = time == 1 ? bands[(size_t) band] : closer (now, bands[(size_t) band], speed);
                filter = area (now);
            }
            double v = source[i];
            for (auto& p : past)  // twice, so it is steeper
            {
                const double y = (filter.b0 * v + filter.b1 * p.x1 + filter.b2 * p.x2 - filter.a1 * p.y1 - filter.a2 * p.y2) / filter.a0;
                p.add (v, y);
                v = y;
            }
            samples[i] += amount * (open * (float) v - samples[i]);
        }
    }

private:
    static constexpr int step = 32;
    static void fade (float& value, float target) { value += std::clamp (target - value, -0.001f, 0.001f); }
    BandFilter area (const Band& b) const
    {
        const double w = 2.0 * BandFilter::pi * b.frequency / rate, c = std::cos (w);
        const double alpha = std::sin (w) / (2.0 * (b.kind == Band::bell ? b.q : 0.7071f));
        BandFilter f;
        f.a0 = 1.0 + alpha;
        f.a1 = -2.0 * c;
        f.a2 = 1.0 - alpha;
        f.b0 = b.kind == Band::bell ? alpha : b.kind == Band::lowShelf ? 0.5 * (1.0 - c) : 0.5 * (1.0 + c);
        f.b1 = b.kind == Band::bell ? 0.0 : b.kind == Band::lowShelf ? 1.0 - c : -1.0 - c;
        f.b2 = b.kind == Band::bell ? -alpha : f.b0;
        return f;
    }

    double rate;
    float speed, amount = 0.0f, open = 1.0f;  // how much of the area is heard, and 0 on the way to another band
    int band = 0;
    long long time = 0;
    Band now;
    BandFilter filter;
    std::array<Past, 2> past;
};
