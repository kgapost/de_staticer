// Cleans one channel of live audio at 96 kHz. The network only knows 48 kHz, so it works
// on a 48 kHz copy. Only what it changed is added to the original, which keeps everything
// above 20 kHz untouched.
#pragma once
#include "Cleaner.h"
#include <array>

class Cleaner96
{
public:
    static constexpr int rate = 96000;
    static constexpr int half = 31, taps = 2 * half + 1;    // the filter between the two rates
    static constexpr int delay = 2 * Cleaner::delay + 2 * half;

    explicit Cleaner96 (const float* weights);
    void reset();
    void process (float* samples, int count);
    void setStrength (float s) { cleaner.setStrength (s); }
    void setPause (float db) { cleaner.setPause (db); }
    void setRange (float from, float to) { cleaner.setRange (from, to); }
    void setFreeze (bool f) { cleaner.setFreeze (f); }
    void setReduction (Reduction* r, bool report) { cleaner.setReduction (r, report); }

private:
    using History = std::array<float, 2 * taps>;  // everything twice, so it can be read in one go
    float filter (const History&) const;

    Cleaner cleaner;
    std::array<float, taps> weight {};
    History input {}, change {};
    std::array<float, Cleaner::delay> low {};
    std::array<float, delay> original {};
    int place = 0, lowPlace = 0, originalPlace = 0;
    bool second = false;
};
