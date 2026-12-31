// Cleans one channel of live audio at 96 kHz. The cleaner only knows 48 kHz, so it works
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

    explicit Cleaner96 (const float* weights) : Cleaner96 (Cleaner (weights)) {}
    explicit Cleaner96 (Finder::Method method) : Cleaner96 (Cleaner (method)) {}
    void reset();
    void process (float* samples, int count);
    void setAmounts (const float* a) { cleaner.setAmounts (a); }
    void setPause (float db) { cleaner.setPause (db); }
    void setReduction (Reduction* r, bool report) { cleaner.setReduction (r, report); }

private:
    explicit Cleaner96 (Cleaner&&);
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
