// Cleans one channel of live audio at 48 kHz, with a network or with a Finder. Plain C++, no JUCE.
#pragma once
#include "Finder.h"
#include "Network.h"
#include "Reduction.h"
#include <complex>
#include <memory>
#include <vector>

class Cleaner
{
public:
    static constexpr int rate = 48000;
    static constexpr int window = 2048, hop = 1024;
    // One window, plus one hop in which the work is spread out evenly.
    static constexpr int delay = window + hop;

    explicit Cleaner (const float* weights);  // with a network
    explicit Cleaner (Finder::Method);        // without
    void reset();
    void process (float* samples, int count);

    // How much of every correction is applied, in dB, for every frequency (see Amounts): 0 = nothing,
    // 1 = all of it, 2 = twice as much. They are read again in every block.
    void setAmounts (const float* a) { amounts = a; }

    // Sound this much quieter than the music is a pause: it is cleaned, but not learnt from.
    void setPause (float db);

    // Where to keep the reduction. Of two engines that share one, only one may report to it.
    // While it is holding (Freeze), the held reduction is applied, whatever is played.
    void setReduction (Reduction* r, bool report) { reduction = r; reports = report; }

    // For tests: use this volume all the time instead of following the loudness.
    void setFixedVolume (float v) { fixedVolume = v; }

private:
    Cleaner (Network*, Finder*);
    void startBlock();
    void finishBlock();
    void workUntil (int position);
    void updateVolume();
    void notice (bool music);
    void forget();
    void transform (bool inverse);
    void correct();

    std::unique_ptr<Network> network;  // one of these two
    std::unique_ptr<Finder> finder;
    std::vector<float> shape, input, mix, ready;
    std::vector<std::complex<float>> spectrum, twiddle;
    float re[Network::bins] {}, im[Network::bins] {};
    int position = 0, nextStep = 0, costDone = 0, costTotal = 0;
    bool odd = false, silent = true, finished = true;
    float volume = 0.0f, fixedVolume = 0.0f, pauseDb = -30.0f;
    double power = 0.0, quietPart = 1e-3;
    int powerBlocks = 0, quietBlocks = 0;
    const float* amounts = nullptr;
    Reduction* reduction = nullptr;
    bool reports = false;
};
