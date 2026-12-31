// The three methods without a network. They look at the last 8 seconds of every small frequency band, not
// at the pauses, and turn down what does not behave like music. Plain C++, no JUCE.
//
// peaks       Pulls the major resonances down, like one does by hand in an equalizer with a spectrum. Clear
//             peaks alone say nothing, because every harmonic of a note is one. So this compares every
//             peak with the other peaks near it, in two ways:
//             - how far it stands out in its weaker moments. Notes come and go, and a tone stays.
//             - how loud its strongest harmonics are, compared to the ones around it. A resonance is silent
//               until a note hits it. The sound between the harmonics must stand out there too.
// variance    Turns down the bands with the smallest variance of their level: a steady tone.
// covariance  Turns down the bands with the smallest covariance with all the others: they do not follow
//             the music. Their own variance must be small too, because single notes also go their own way.
#pragma once
#include "Network.h"
#include <vector>

class Finder
{
public:
    enum Method { peaks, variance, covariance };
    static constexpr int bins = Network::bins;

    explicit Finder (Method);
    void reset();

    // One block of sound, "volume" times as loud as it came in. In a pause it does not learn.
    void process (float* re, float* im, float volume, bool learn);

private:
    static constexpr int remembered = 375, needed = 94;     // blocks: 8 and 2 seconds
    static constexpr int turns = 8, atOnce = bins / turns;  // the bands are looked at in turns
    void standOut (const float* level, float* out);
    void standOutOfHarmonics (const float* level, float* out);
    void remember (const float* values, const float* harmonics, float loudness);
    void look();
    void lookAt (int band);
    void chooseTones();
    void chooseResonances();
    void chooseStill();
    void addUp();

    const Method method;
    std::vector<float> history;       // of every band, in dB: how far it stood out, or how loud it was
    std::vector<float> strongHistory; // the same compared to the harmonics around it, only for peaks
    std::vector<int> first, last;     // what is around a band
    std::vector<double> sum;
    std::vector<float> sorted;
    std::vector<float> all, power;    // of every block: the levels of all audible bands together, and the loudness
    float usual[bins] {};             // in dB. When it is much louder than this, it is a note.
    float weak[bins] {}, strong[bins] {}, mean[bins] {}, score[bins] {};
    float wanted[bins] {}, cut[bins] {};            // in dB. A loud note on top of it is left alone.
    float wantedAlways[bins] {}, cutAlways[bins] {};  // for resonances: there, the note itself is too loud
    bool audible[bins] {};
    int place = 0, heard = 0, next = 0, count = 0;  // count: of the audible bands
};
