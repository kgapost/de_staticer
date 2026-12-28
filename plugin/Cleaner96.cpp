#include "Cleaner96.h"
#include <cmath>
#include <utility>

// A low-pass filter at 24 kHz: flat up to about 20 kHz, and -80 dB from about 28 kHz.
Cleaner96::Cleaner96 (const float* weights) : cleaner (weights)
{
    constexpr double pi = 3.14159265358979323846;
    const auto bessel = [] (double x)
    {
        double sum = 1.0, term = 1.0;
        for (int k = 1; k < 40; ++k)
            sum += term *= (x / (2 * k)) * (x / (2 * k));
        return sum;
    };
    double total = 0.0;
    std::array<double, taps> w {};
    for (int i = 0; i < taps; ++i)
    {
        const double t = i - half, r = t / (half + 1);
        w[(size_t) i] = (i == half ? 0.5 : std::sin (0.5 * pi * t) / (pi * t)) * bessel (8.0 * std::sqrt (1.0 - r * r));
        total += w[(size_t) i];
    }
    for (int i = 0; i < taps; ++i)
        weight[(size_t) i] = (float) (w[(size_t) i] / total);
    reset();
}

void Cleaner96::reset()
{
    cleaner.reset();
    input.fill (0.0f);
    change.fill (0.0f);
    low.fill (0.0f);
    original.fill (0.0f);
    place = lowPlace = originalPlace = 0;
    second = false;
}

float Cleaner96::filter (const History& h) const
{
    float sum = 0.0f;
    for (int i = 0; i < taps; ++i)
        sum += weight[(size_t) i] * h[(size_t) (place + i)];
    return sum;
}

void Cleaner96::process (float* samples, int count)
{
    for (int i = 0; i < count; ++i)
    {
        input[(size_t) place] = input[(size_t) (place + taps)] = samples[i];
        const int newest = place;
        place = (place + 1) % taps;  // from here on, the oldest sample
        float changed = 0.0f;
        if (second)  // every second sample exists at 48 kHz too
        {
            float x = filter (input);
            const float before = std::exchange (low[(size_t) lowPlace], x);
            lowPlace = (lowPlace + 1) % Cleaner::delay;
            cleaner.process (&x, 1);
            changed = 2.0f * (x - before);  // twice, because the samples in between are zero
        }
        second = ! second;
        change[(size_t) newest] = change[(size_t) (newest + taps)] = changed;
        const float old = std::exchange (original[(size_t) originalPlace], samples[i]);
        originalPlace = (originalPlace + 1) % delay;
        samples[i] = old + filter (change);
    }
}
